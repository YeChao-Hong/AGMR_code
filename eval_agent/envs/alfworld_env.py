import re
import json
import logging
from typing import Any, Dict, List, Tuple, Optional

from eval_agent.envs import BaseEnv
from eval_agent.tasks import AlfWorldTask
from eval_agent.prompt import prompt_with_icl
from eval_agent.utils.datatypes import State
from eval_agent.utils.memory import (
    extract_task_name_from_observation,
    find_most_similar_trajectory,
    find_trajectory_by_task_name,
    load_trajectory_data,
    format_memory_for_prompt
)


logger = logging.getLogger("agent_frame")


def process_ob(ob):
    if ob.startswith('You arrive at loc '):
        ob = ob[ob.find('. ')+2:]
    return ob


class AlfWorldEnv(BaseEnv):
    def __init__(
        self,
        task: AlfWorldTask,
        use_memory: bool = False,
        memory_path: Optional[str] = None,
        use_embedding: bool = False,
        embedding_model: str = "Qwen/Qwen3-Embedding-8B",
        memory_threshold: float = 0.3,
        forced_memory_task: Optional[str] = None,
        memory_override_by_task_id: Optional[Dict[str, Dict[str, Any]]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.task: AlfWorldTask = task
        self.env = task.env
        self.state = State()
        self.use_memory = use_memory
        self.memory_data = None
        self.use_embedding = use_embedding
        self.embedding_model = embedding_model
        self.memory_threshold = memory_threshold
        self.forced_memory_task = forced_memory_task
        self.memory_override_by_task_id = memory_override_by_task_id or {}

        # Load memory data if enabled
        if self.use_memory and memory_path:
            try:
                self.memory_data = load_trajectory_data(memory_path)
                logger.info(f"Loaded {len(self.memory_data)} trajectories for memory")
                if self.use_embedding:
                    logger.info(f"Using embedding-based matching with model: {embedding_model}")
                    # Adjust threshold for embedding-based matching (typically higher)
                    if self.memory_threshold < 0.5:
                        self.memory_threshold = 0.5
                        logger.info(f"Adjusted threshold to {self.memory_threshold} for embedding matching")
                else:
                    logger.info(f"Using sequence-based matching")
                if self.forced_memory_task:
                    logger.info(f"Using forced memory task: {self.forced_memory_task}")
            except Exception as e:
                logger.warning(f"Failed to load memory data: {e}")
                self.use_memory = False

    def _get_memory_override_for_current_task(self) -> Optional[Dict[str, Any]]:
        if not self.memory_override_by_task_id:
            return None

        task_id = getattr(self.task, "task_id", None)
        if task_id is None:
            return None

        return (
            self.memory_override_by_task_id.get(task_id)
            or self.memory_override_by_task_id.get(str(task_id))
        )

    def parse_action(self, llm_output: str) -> str:
        llm_output = llm_output.strip()
        pattern = re.compile(r"Action:\s?(.*)", re.DOTALL)
        action = re.findall(pattern, llm_output)[0]
        assert action is not None
        return action
    
    def conduct_action(self, action: str):
        observation, reward, done, info = self.env.step([action])
        observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]
        return observation, reward, done
    
    def step(self, llm_output: str) -> Tuple[str, State]:
        self.state.history.append({
            "role": "assistant",
            "content": llm_output
        })
        try:
            action = self.parse_action(llm_output)
            observation, reward, done = self.conduct_action(action)
        except Exception as e:
            # logger.debug(f"Agent failed with error: {e}")
            self.state.success = False
            self.state.finished = False
            self.state.reward=0
            observation = f"Observation: Error Input. Your input must contains 'Action: '"
            self.state.history.append({
                "role": "user",
                "content": observation,
            })
            self.state.steps += 1
            if self.state.steps >= self.max_steps:
                self.state.finished = True
                self.state.success = False
                self.state.terminate_reason = "max_steps"
                self.state.reward = 0
            return observation, self.state


        observation = f"Observation: {observation}"

        # Check if this observation contains a new task
        # If so, inject memory for the new task
        if "Your task is to:" in observation and self.use_memory and self.memory_data:
            task_name = extract_task_name_from_observation(observation)
            if task_name:
                logger.info(f"Detected new task in step: {task_name}")
                memory_override = self._get_memory_override_for_current_task()
                if memory_override and memory_override.get("trajectory"):
                    matched_trajectory = memory_override.get("trajectory")
                    matched_task = memory_override.get("memory_matched_task")
                    similarity = memory_override.get("memory_similarity")
                elif self.forced_memory_task:
                    matched_trajectory, matched_task = find_trajectory_by_task_name(
                        self.forced_memory_task, self.memory_data
                    )
                    similarity = 1.0 if matched_trajectory else None
                    if matched_trajectory:
                        logger.info(
                            f"Using forced memory for new task '{task_name}': {matched_task}"
                        )
                else:
                    matched_trajectory, matched_task, similarity = find_most_similar_trajectory(
                        task_name,
                        self.memory_data,
                        threshold=self.memory_threshold,
                        use_embedding=self.use_embedding,
                        embedding_model=self.embedding_model
                    )
                if matched_trajectory:
                    memory_str = format_memory_for_prompt(matched_trajectory)
                    logger.info(f"Found matching trajectory for new task: {task_name}")
                    # Prepend memory to the observation
                    observation = memory_str + "\n" + observation
                else:
                    logger.info(f"No matching trajectory found for new task: {task_name}")

        self.state.history.append({
            "role": "user",
            "content": observation,
        })

        self.state.steps += 1
        if self.state.steps >= self.max_steps:
            self.state.finished = True
            self.state.success = False
            self.state.terminate_reason = "max_steps"
            self.state.reward = reward

        if done:
            self.state.finished = True
            self.state.success = True
            self.state.terminate_reason = "success"
            self.state.reward = reward

        return observation, self.state

    def reset(self) -> Tuple[str, State]:
        self.state = State()
        self.state.error = self.task.game_file
        cur_task = self.task.observation

        # Try to find and inject memory if enabled
        memory_str = ""
        if self.use_memory and self.memory_data:
            task_name = extract_task_name_from_observation(cur_task)
            if task_name:
                logger.info(f"Extracted task name: {task_name}")
                memory_override = self._get_memory_override_for_current_task()
                if memory_override and memory_override.get("trajectory"):
                    matched_trajectory = memory_override.get("trajectory")
                    matched_task = memory_override.get("memory_matched_task")
                    similarity = memory_override.get("memory_similarity")
                    logger.info(
                        f"Using runtime memory override for task_id={self.task.task_id}, "
                        f"matched_task='{matched_task}'"
                    )
                elif self.forced_memory_task:
                    matched_trajectory, matched_task = find_trajectory_by_task_name(
                        self.forced_memory_task, self.memory_data
                    )
                    similarity = 1.0 if matched_trajectory else None
                    if matched_trajectory:
                        logger.info(
                            f"Using forced memory task '{matched_task}' for current task '{task_name}'"
                        )
                    else:
                        logger.warning(
                            f"Forced memory task '{self.forced_memory_task}' not found in memory file"
                        )
                else:
                    matched_trajectory, matched_task, similarity = find_most_similar_trajectory(
                        task_name,
                        self.memory_data,
                        threshold=self.memory_threshold,
                        use_embedding=self.use_embedding,
                        embedding_model=self.embedding_model
                    )
                if matched_trajectory:
                    memory_str = format_memory_for_prompt(matched_trajectory)
                    logger.info(f"Found matching trajectory for task: {task_name}")
                    # Store memory metadata in state
                    self.state.memory_used = True
                    if memory_override and memory_override.get("trajectory"):
                        self.state.memory_match_method = memory_override.get(
                            "memory_match_method",
                            "runtime_override",
                        )
                    elif self.forced_memory_task:
                        self.state.memory_match_method = "forced_exact"
                    else:
                        self.state.memory_match_method = "embedding" if self.use_embedding else "sequence"
                    self.state.memory_matched_task = matched_task
                    self.state.memory_similarity = similarity
                else:
                    logger.info(f"No matching trajectory found for task: {task_name}")

        # Inject memory into the instruction if available
        if memory_str:
            instruction_with_memory = self.instruction + "\n\n" + memory_str
        else:
            instruction_with_memory = self.instruction

        observation, messages = prompt_with_icl(instruction_with_memory, self.raw_icl, cur_task, 1)
        if self.icl_format == 'first':
            self.state.history.append({
                "role": "user",
                "content": observation,
            })
        elif self.icl_format == 'conversation':
            self.state.history = messages

        print(self.state)
        return observation, self.state



# import re
# import json
# import logging
# from typing import Any, Dict, List, Tuple, Optional

# from eval_agent.envs import BaseEnv
# from eval_agent.tasks import AlfWorldTask
# from eval_agent.prompt import prompt_with_icl
# from eval_agent.utils.datatypes import State
# from eval_agent.utils.memory import (
#     extract_task_name_from_observation,
#     find_most_similar_trajectory,
#     load_trajectory_data,
#     format_memory_for_prompt
# )


# logger = logging.getLogger("agent_frame")


# def process_ob(ob):
#     if ob.startswith('You arrive at loc '):
#         ob = ob[ob.find('. ')+2:]
#     return ob


# class AlfWorldEnv(BaseEnv):
#     def __init__(
#         self,
#         task: AlfWorldTask,
#         use_memory: bool = False,
#         memory_path: Optional[str] = None,
#         use_embedding: bool = False,
#         embedding_model: str = "Qwen/Qwen3-Embedding-8B",
#         memory_threshold: float = 0.3,
#         **kwargs,
#     ):
#         super().__init__(**kwargs)
#         self.task: AlfWorldTask = task
#         self.env = task.env
#         self.state = State()
#         self.use_memory = use_memory
#         self.memory_data = None
#         self.use_embedding = use_embedding
#         self.embedding_model = embedding_model
#         self.memory_threshold = memory_threshold

#         # Load memory data if enabled
#         if self.use_memory and memory_path:
#             try:
#                 self.memory_data = load_trajectory_data(memory_path)
#                 logger.info(f"Loaded {len(self.memory_data)} trajectories for memory")
#                 if self.use_embedding:
#                     logger.info(f"Using embedding-based matching with model: {embedding_model}")
#                     # Adjust threshold for embedding-based matching (typically higher)
#                     if self.memory_threshold < 0.5:
#                         self.memory_threshold = 0.5
#                         logger.info(f"Adjusted threshold to {self.memory_threshold} for embedding matching")
#                 else:
#                     logger.info(f"Using sequence-based matching")
#             except Exception as e:
#                 logger.warning(f"Failed to load memory data: {e}")
#                 self.use_memory = False

#     def parse_action(self, llm_output: str) -> str:
#         llm_output = llm_output.strip()
#         pattern = re.compile(r"Action:\s?(.*)", re.DOTALL)
#         action = re.findall(pattern, llm_output)[0]
#         assert action is not None
#         return action
    
#     def conduct_action(self, action: str):
#         observation, reward, done, info = self.env.step([action])
#         observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]
#         return observation, reward, done
    
#     def step(self, llm_output: str) -> Tuple[str, State]:
#         self.state.history.append({
#             "role": "assistant",
#             "content": llm_output
#         })
#         try:
#             action = self.parse_action(llm_output)
#             observation, reward, done = self.conduct_action(action)
#         except Exception as e:
#             # logger.debug(f"Agent failed with error: {e}")
#             self.state.success = False
#             self.state.finished = False
#             self.state.reward=0
#             observation = f"Observation: Error Input. Your input must contains 'Action: '"
#             self.state.history.append({
#                 "role": "user",
#                 "content": observation,
#             })
#             self.state.steps += 1
#             if self.state.steps >= self.max_steps:
#                 self.state.finished = True
#                 self.state.success = False
#                 self.state.terminate_reason = "max_steps"
#                 self.state.reward = 0
#             return observation, self.state


#         observation = f"Observation: {observation}"

#         # Check if this observation contains a new task
#         # If so, inject memory for the new task
#         if "Your task is to:" in observation and self.use_memory and self.memory_data:
#             task_name = extract_task_name_from_observation(observation)
#             if task_name:
#                 logger.info(f"Detected new task in step: {task_name}")
#                 matched_trajectory, matched_task, similarity = find_most_similar_trajectory(
#                     task_name,
#                     self.memory_data,
#                     threshold=self.memory_threshold,
#                     use_embedding=self.use_embedding,
#                     embedding_model=self.embedding_model,
#                     current_observation=observation,
#                     use_two_stage=True,
#                     top_k=10
#                 )
#                 if matched_trajectory:
#                     memory_str = format_memory_for_prompt(matched_trajectory)
#                     logger.info(f"Found matching trajectory for new task: {task_name}")
#                     # Prepend memory to the observation
#                     observation = memory_str + "\n" + observation
#                 else:
#                     logger.info(f"No matching trajectory found for new task: {task_name}")

#         self.state.history.append({
#             "role": "user",
#             "content": observation,
#         })

#         self.state.steps += 1
#         if self.state.steps >= self.max_steps:
#             self.state.finished = True
#             self.state.success = False
#             self.state.terminate_reason = "max_steps"
#             self.state.reward = reward

#         if done:
#             self.state.finished = True
#             self.state.success = True
#             self.state.terminate_reason = "success"
#             self.state.reward = reward

#         return observation, self.state

#     def reset(self) -> Tuple[str, State]:
#         self.state = State()
#         self.state.error = self.task.game_file
#         cur_task = self.task.observation

#         # Try to find and inject memory if enabled
#         memory_str = ""
#         if self.use_memory and self.memory_data:
#             task_name = extract_task_name_from_observation(cur_task)
#             if task_name:
#                 logger.info(f"Extracted task name: {task_name}")
#                 matched_trajectory, matched_task, similarity = find_most_similar_trajectory(
#                     task_name,
#                     self.memory_data,
#                     threshold=self.memory_threshold,
#                     use_embedding=self.use_embedding,
#                     embedding_model=self.embedding_model,
#                     current_observation=cur_task,
#                     use_two_stage=True,
#                     top_k=10
#                 )
#                 if matched_trajectory:
#                     memory_str = format_memory_for_prompt(matched_trajectory)
#                     logger.info(f"Found matching trajectory for task: {task_name}")
#                     # Store memory metadata in state
#                     self.state.memory_used = True
#                     self.state.memory_match_method = "two_stage_topk_embedding" if self.use_embedding else "two_stage_topk_sequence"
#                     self.state.memory_matched_task = matched_task
#                     self.state.memory_similarity = similarity
#                 else:
#                     logger.info(f"No matching trajectory found for task: {task_name}")

#         # Inject memory into the instruction if available
#         if memory_str:
#             instruction_with_memory = self.instruction + "\n\n" + memory_str
#         else:
#             instruction_with_memory = self.instruction

#         observation, messages = prompt_with_icl(instruction_with_memory, self.raw_icl, cur_task, 1)
#         if self.icl_format == 'first':
#             self.state.history.append({
#                 "role": "user",
#                 "content": observation,
#             })
#         elif self.icl_format == 'conversation':
#             self.state.history = messages
#         return observation, self.state



# import re
# import json
# import logging
# from typing import Any, Dict, List, Tuple, Optional

# from eval_agent.envs import BaseEnv
# from eval_agent.tasks import AlfWorldTask
# from eval_agent.prompt import prompt_with_icl
# from eval_agent.utils.datatypes import State
# from eval_agent.utils.memory import (
#     extract_task_name_from_observation,
#     find_most_similar_trajectory,
#     load_trajectory_data,
#     format_memory_for_prompt
# )


# logger = logging.getLogger("agent_frame")


# def process_ob(ob):
#     if ob.startswith('You arrive at loc '):
#         ob = ob[ob.find('. ')+2:]
#     return ob


# class AlfWorldEnv(BaseEnv):
#     def __init__(
#         self,
#         task: AlfWorldTask,
#         use_memory: bool = False,
#         memory_path: Optional[str] = None,
#         use_embedding: bool = False,
#         embedding_model: str = "Qwen/Qwen3-Embedding-8B",
#         memory_threshold: float = 0.3,
#         **kwargs,
#     ):
#         super().__init__(**kwargs)
#         self.task: AlfWorldTask = task
#         self.env = task.env
#         self.state = State()
#         self.use_memory = use_memory
#         self.memory_data = None
#         self.use_embedding = use_embedding
#         self.embedding_model = embedding_model
#         self.memory_threshold = memory_threshold

#         # Load memory data if enabled
#         if self.use_memory and memory_path:
#             try:
#                 self.memory_data = load_trajectory_data(memory_path)
#                 logger.info(f"Loaded {len(self.memory_data)} trajectories for memory")
#                 if self.use_embedding:
#                     logger.info(f"Using embedding-based matching with model: {embedding_model}")
#                     # Adjust threshold for embedding-based matching (typically higher)
#                     if self.memory_threshold < 0.5:
#                         self.memory_threshold = 0.5
#                         logger.info(f"Adjusted threshold to {self.memory_threshold} for embedding matching")
#                 else:
#                     logger.info(f"Using sequence-based matching")
#             except Exception as e:
#                 logger.warning(f"Failed to load memory data: {e}")
#                 self.use_memory = False

#     def parse_action(self, llm_output: str) -> str:
#         llm_output = llm_output.strip()
#         pattern = re.compile(r"Action:\s?(.*)", re.DOTALL)
#         action = re.findall(pattern, llm_output)[0]
#         assert action is not None
#         return action
    
#     def conduct_action(self, action: str):
#         observation, reward, done, info = self.env.step([action])
#         observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]
#         return observation, reward, done
    
#     def step(self, llm_output: str) -> Tuple[str, State]:
#         self.state.history.append({
#             "role": "assistant",
#             "content": llm_output
#         })
#         try:
#             action = self.parse_action(llm_output)
#             observation, reward, done = self.conduct_action(action)
#         except Exception as e:
#             # logger.debug(f"Agent failed with error: {e}")
#             self.state.success = False
#             self.state.finished = False
#             self.state.reward=0
#             observation = f"Observation: Error Input. Your input must contains 'Action: '"
#             self.state.history.append({
#                 "role": "user",
#                 "content": observation,
#             })
#             self.state.steps += 1
#             if self.state.steps >= self.max_steps:
#                 self.state.finished = True
#                 self.state.success = False
#                 self.state.terminate_reason = "max_steps"
#                 self.state.reward = 0
#             return observation, self.state


#         observation = f"Observation: {observation}"
#         self.state.history.append({
#             "role": "user",
#             "content": observation,
#         })

#         self.state.steps += 1
#         if self.state.steps >= self.max_steps:
#             self.state.finished = True
#             self.state.success = False
#             self.state.terminate_reason = "max_steps"
#             self.state.reward = reward

#         if done:
#             self.state.finished = True
#             self.state.success = True
#             self.state.terminate_reason = "success"
#             self.state.reward = reward

#         return observation, self.state

#     def reset(self) -> Tuple[str, State]:
#         self.state = State()
#         self.state.error = self.task.game_file
#         cur_task = self.task.observation

#         # Try to find and inject memory if enabled
#         memory_str = ""
#         if self.use_memory and self.memory_data:
#             task_name = extract_task_name_from_observation(cur_task)
#             if task_name:
#                 logger.info(f"Extracted task name: {task_name}")
#                 matched_trajectory, matched_task, similarity = find_most_similar_trajectory(
#                     task_name,
#                     self.memory_data,
#                     threshold=self.memory_threshold,
#                     use_embedding=self.use_embedding,
#                     embedding_model=self.embedding_model
#                 )
#                 if matched_trajectory:
#                     memory_str = format_memory_for_prompt(matched_trajectory)
#                     logger.info(f"Found matching trajectory for task: {task_name}")
#                     # Store memory metadata in state
#                     self.state.memory_used = True
#                     self.state.memory_match_method = "embedding" if self.use_embedding else "sequence"
#                     self.state.memory_matched_task = matched_task
#                     self.state.memory_similarity = similarity
#                 else:
#                     logger.info(f"No matching trajectory found for task: {task_name}")

#         # Inject memory into the task description if available
#         if memory_str:
#             cur_task_with_memory = memory_str + cur_task
#         else:
#             cur_task_with_memory = cur_task

#         observation, messages = prompt_with_icl(self.instruction, self.raw_icl, cur_task_with_memory, 1)
#         if self.icl_format == 'first':
#             self.state.history.append({
#                 "role": "user",
#                 "content": observation,
#             })
#         elif self.icl_format == 'conversation':
#             self.state.history = messages
#         return observation, self.state
