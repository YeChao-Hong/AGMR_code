import re
import json
import logging
from typing import Tuple, Optional, Dict, Any

from scienceworld import ScienceWorldEnv

from eval_agent.envs import BaseEnv
from eval_agent.tasks import SciWorldTask
from eval_agent.prompt import prompt_with_icl
from eval_agent.utils.datatypes import State
from eval_agent.utils.memory import (
    find_most_similar_trajectory,
    find_trajectory_by_task_name,
    format_memory_for_prompt,
    load_trajectory_data,
)


logger = logging.getLogger("agent_frame")


class SciWorldEnv(BaseEnv):
    def __init__(
        self,
        task: SciWorldTask,
        env: ScienceWorldEnv,
        use_memory: bool = False,
        memory_path: Optional[str] = None,
        use_embedding: bool = False,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        memory_threshold: float = 0.3,
        forced_memory_task: Optional[str] = None,
        memory_override_by_task_id: Optional[Dict[str, Dict[str, Any]]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.task: SciWorldTask = task
        self.env = env
        self.max_steps_dict = json.load(open("eval_agent/data/sciworld/max_steps.json"))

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
        pattern = re.compile(r"Action: (.*)", re.DOTALL)
        action = re.findall(pattern, llm_output)[0]
        assert action is not None
        return action
    
    def step(self, llm_output: str) -> Tuple[str, State]:
        self.state.history.append({
            "role": "assistant",
            "content": llm_output
        })
        try:
            action = self.parse_action(llm_output)
        except:
            observation = f"Observation: Invalid format. The input must contains 'Action: '"
            self.state.history.append({
                "role": "user",
                "content": observation,
            })
            self.state.steps += 1
            self.state.reward = 0
            if self.state.steps >= self.max_steps:
                self.state.finished = True
                self.state.success = False
                self.state.terminate_reason = "max_steps"
                self.state.reward = 0
            return observation, self.state
        try:
            observation, _, done, info = self.env.step(action)
            reward = info['raw_score']
            observation = f"Observation: {observation}"
            if self.state.reward is None or reward > self.state.reward:
                self.state.reward = reward
            # available_actions = self.env.get_available_actions()
            # observation = f"Observation:\n{observation}\n\nAvailable Actions:\n{available_actions}"
        except AssertionError:
            observation = 'Observation: Invalid action!'
            done = False

        self.state.history.append({
            "role": "user",
            "content": f"{observation}",
        })

        self.state.steps += 1
        if self.state.steps >= self.max_steps:
            self.state.finished = True
            self.state.success = False
            self.state.terminate_reason = "max_steps"
            # self.state.reward = 0

        if done:
            self.state.finished = True
            self.state.success = True
            self.state.terminate_reason = "success"
            # self.state.reward = reward

        return observation, self.state

    def extract_sciworld_task(self, task_desc: str) -> Optional[str]:
        """
        Extract task description from ScienceWorld task.
        The task_desc from info['taskDesc'] may contain prefixes like "Task Description:\nYour task is to..."
        We need to remove these prefixes to match with memory data which only contains the core task description.
        """
        if not task_desc:
            return None

        # Convert to lowercase for consistency
        task_desc = task_desc.strip().lower()

        # Remove common prefixes
        prefixes_to_remove = [
            "task description:",
            "your task is to",
            "task:",
        ]

        for prefix in prefixes_to_remove:
            if task_desc.startswith(prefix):
                task_desc = task_desc[len(prefix):].strip()

        return task_desc

    def reset(self) -> Tuple[str, State]:
        self.state = State()
        self.max_steps = self.max_steps_dict[self.task.sub_task_name]
        self.env.load(self.task.sub_task_name, self.task.variation_idx, simplificationStr="easy", generateGoldPath=False)
        obs, info = self.env.reset()
        cur_task = info['taskDesc']

        # Try to find and inject memory if enabled
        memory_str = ""
        if self.use_memory and self.memory_data:
            task_description = self.extract_sciworld_task(cur_task)
            if task_description:
                logger.info(f"Extracted SciWorld task: {task_description}")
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
                            f"Using forced memory task '{matched_task}' for current task '{task_description}'"
                        )
                    else:
                        logger.warning(
                            f"Forced memory task '{self.forced_memory_task}' not found in memory file"
                        )
                else:
                    matched_trajectory, matched_task, similarity = find_most_similar_trajectory(
                        task_description,
                        self.memory_data,
                        threshold=self.memory_threshold,
                        use_embedding=self.use_embedding,
                        embedding_model=self.embedding_model
                    )
                if matched_trajectory:
                    memory_str = format_memory_for_prompt(matched_trajectory)
                    logger.info(f"Found matching trajectory for task: {task_description}")
                    logger.info(f"Matched with: {matched_task} (similarity: {similarity:.3f})")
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
                    logger.info(f"No matching trajectory found for task: {task_description}")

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
        return observation, self.state
