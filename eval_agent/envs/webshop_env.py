import re
import logging
from typing import Tuple, Optional

from eval_agent.envs import BaseEnv
from eval_agent.tasks import WebShopTask
from eval_agent.prompt import prompt_with_icl
from eval_agent.utils.datatypes import State
from eval_agent.utils.memory import (
    find_most_similar_trajectory,
    find_trajectory_by_task_name,
    format_memory_for_prompt,
    load_trajectory_data,
)
from webshop.web_agent_site.envs import WebAgentTextEnv


logger = logging.getLogger("agent_frame")


class WebShopEnv(BaseEnv):
    def __init__(
        self,
        task: WebShopTask,
        env: WebAgentTextEnv,
        use_memory: bool = False,
        memory_path: Optional[str] = None,
        use_embedding: bool = False,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        memory_threshold: float = 0.3,
        forced_memory_task: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.task: WebShopTask = task
        self.session_id = self.task.session_id
        self.session = {}
        self.env = env

        self.state = State()
        self.use_memory = use_memory
        self.memory_data = None
        self.use_embedding = use_embedding
        self.embedding_model = embedding_model
        self.memory_threshold = memory_threshold
        self.forced_memory_task = forced_memory_task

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
            observation, reward, done, info = self.env.step(action=action)
            observation = f"Observation:\n{observation}"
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
            self.state.reward = 0

        if done:
            self.state.finished = True
            self.state.success = True
            self.state.terminate_reason = "success"
            self.state.reward = reward

        return observation, self.state
    
    def extract_webshop_task(self, observation: str) -> Optional[str]:
        """
        Extract task description from WebShop observation.
        Example: "WebShop [SEP] Instruction: [SEP] i need a long clip-in hair extension..."
        Returns: "i need a long clip-in hair extension..."
        """
        pattern = r"Instruction:\s*\[SEP\]\s*(.+?)\s*\[SEP\]"
        match = re.search(pattern, observation, re.IGNORECASE)
        if match:
            return match.group(1).strip().lower()
        return None

    def reset(self) -> Tuple[str, State]:
        self.state = State()
        self.env.reset(self.session_id)
        cur_task = self.env.observation

        # Try to find and inject memory if enabled
        memory_str = ""
        if self.use_memory and self.memory_data:
            task_description = self.extract_webshop_task(cur_task)
            if task_description:
                logger.info(f"Extracted WebShop task: {task_description}")
                if self.forced_memory_task:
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
                    if self.forced_memory_task:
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
