"""
Multi-stage trajectory analysis module for memory enhancement/simplification.

This module implements a 4-stage process:
1. Extract and format task trajectory from completed task
2. Generate reflection prompt and get LLM analysis
3. Enhance/simplify segments based on LLM output
4. Update memory trajectory and save to file
"""

import json
import re
from typing import Dict, List, Any, Tuple
from eval_agent.utils.prompt_segmentation import segment_prompt, MEMORY_INTRO


class TrajectoryAnalyzer:
    """Analyzes task trajectories and updates memory trajectories."""

    def __init__(self, agent, memory_path: str, output_path: str):
        """
        Initialize the trajectory analyzer.

        Args:
            agent: The LLM agent to use for analysis
            memory_path: Path to the original memory trajectory file
            output_path: Path to save modified memory trajectories
        """
        self.agent = agent
        self.memory_path = memory_path
        self.output_path = output_path

        # Load memory trajectories
        with open(memory_path, 'r') as f:
            self.memory_trajectories = json.load(f)

    def extract_task_trajectory(self, state_dict: Dict[str, Any]) -> str:
        """
        Stage 1: Extract task trajectory from state dict.
        Removes content before "You are in the middle of a room."

        Args:
            state_dict: The state dictionary containing conversations

        Returns:
            Formatted task trajectory as string
        """
        conversations = state_dict.get('conversations', [])

        # Find the first "human" message and extract content after "You are in the middle of a room."
        formatted_conversations = []

        for conv in conversations:
            if conv['from'] == 'human':
                content = conv['value']
                # Find "You are in the middle of a room."
                marker = "You are in the middle of a room."
                idx = content.find(marker)
                if idx != -1:
                    # Keep everything from this marker onwards
                    content = content[idx:]
                formatted_conversations.append(f"[Human]: {content}")
            elif conv['from'] == 'gpt':
                formatted_conversations.append(f"[Assistant]: {conv['value']}")

        return "\n\n".join(formatted_conversations)

    def extract_memory_trajectory(self, state_dict: Dict[str, Any]) -> Tuple[str, List[str]]:
        """
        Extract the original memory trajectory from the first human message.

        Args:
            state_dict: The state dictionary containing conversations

        Returns:
            Tuple of (full_memory_text, list_of_segments)
        """
        conversations = state_dict.get('conversations', [])

        # Get the first human message
        first_human_msg = None
        for conv in conversations:
            if conv['from'] == 'human':
                first_human_msg = conv['value']
                break

        if not first_human_msg:
            return "", []

        # Find the memory intro marker
        intro_marker = "Here is a relevant example from memory that may help you solve similar tasks:\n\n"
        intro_idx = first_human_msg.find(intro_marker)

        if intro_idx == -1:
            return "", []

        # Extract memory part (everything after intro marker until the current task starts)
        memory_start = intro_idx + len(intro_marker)

        # Find where current task starts (marked by "<s>\n\n---")
        current_task_marker = "<s>\n\n---"
        current_task_idx = first_human_msg.find(current_task_marker, memory_start)

        if current_task_idx == -1:
            memory_text = first_human_msg[memory_start:]
        else:
            memory_text = first_human_msg[memory_start:current_task_idx]

        return memory_text, []

    def segment_memory_trajectory(
        self,
        first_human_msg: str,
        task_name: str = "alfworld",
    ) -> List[str]:
        """
        Stage 1 (part 2): Segment the memory trajectory using prompt_segmentation.py
        Removes first 2 segments and last 1 segment, then renumbers from 0.

        Args:
            first_human_msg: The first human message containing memory
            task_name: Task/domain name for selecting segmentation strategy

        Returns:
            List of formatted segment strings with numbering
        """
        # Use the segmentation function
        segments = segment_prompt(first_human_msg, task_name=task_name)

        if len(segments) <= 3:
            return []

        # Remove first 2 and last 1 segments
        relevant_segments = segments[2:-1]

        # Format with numbering
        formatted_segments = []
        for i, seg in enumerate(relevant_segments):
            formatted_segments.append(f"=== Segment {i} ===\n{seg}\n")

        return formatted_segments

    def generate_reflection_prompt(
        self,
        task_trajectory: str,
        mem_segments: List[str],
        success: bool
    ) -> str:
        """
        Stage 2: Generate the reflection prompt for LLM analysis.

        Args:
            task_trajectory: The formatted task trajectory
            mem_segments: List of formatted memory segments
            success: Whether the task succeeded

        Returns:
            The complete reflection prompt
        """
        status = "成功" if success else "失败"

        mem_text = "\n".join(mem_segments)

        if success:
            instruction = """请你仔细阅读task trajectory和mem trajectory（总是成功的）。
task执行成功了，请你找出你认为memory中没有发挥作用的segment，输出格式为[simplify] segment[i]。
选择的segment个数应为1~3个。"""
        else:
            instruction = """请你仔细阅读task trajectory和mem trajectory（总是成功的）。
task执行失败了，请你找出导致发生失败的关键步骤（往往与mem中正确的应该执行的步骤不符），
然后选择你觉得mem中关键步骤应该强烈参考的segment。输出格式为[enhance] segment[i]。
选择的segment个数应为1~3个。"""

        prompt = f"""# Task Trajectory (执行{status})

{task_trajectory}

# Memory Trajectory (总是成功的参考示例)

{mem_text}

# 任务

{instruction}

请直接输出你的选择，格式如：[enhance] segment[0]、[simplify] segment[2] 等。"""

        return prompt

    def parse_llm_reflection(self, llm_output: str) -> Dict[str, List[int]]:
        """
        Parse LLM reflection output to extract enhance/simplify decisions.

        Args:
            llm_output: The LLM's response

        Returns:
            Dict with 'enhance' and 'simplify' keys, each containing list of segment indices
        """
        result = {'enhance': [], 'simplify': []}

        # Find all [enhance] segment[i] patterns
        enhance_pattern = r'\[enhance\]\s*segment\[(\d+)\]'
        simplify_pattern = r'\[simplify\]\s*segment\[(\d+)\]'

        for match in re.finditer(enhance_pattern, llm_output, re.IGNORECASE):
            idx = int(match.group(1))
            if idx not in result['enhance']:
                result['enhance'].append(idx)

        for match in re.finditer(simplify_pattern, llm_output, re.IGNORECASE):
            idx = int(match.group(1))
            if idx not in result['simplify']:
                result['simplify'].append(idx)

        return result

    def generate_modification_prompt(
        self,
        segments: List[str],
        decisions: Dict[str, List[int]]
    ) -> str:
        """
        Stage 3: Generate prompt for LLM to enhance/simplify specific segments.

        Args:
            segments: List of memory segments
            decisions: Dict with 'enhance' and 'simplify' segment indices

        Returns:
            The modification prompt
        """
        # Extract only the segments that need modification
        segments_to_modify = []

        for idx in decisions['enhance']:
            if 0 <= idx < len(segments):
                segments_to_modify.append((idx, 'enhance', segments[idx]))

        for idx in decisions['simplify']:
            if 0 <= idx < len(segments):
                segments_to_modify.append((idx, 'simplify', segments[idx]))

        if not segments_to_modify:
            return ""

        # Build the prompt
        prompt_parts = ["请你对以下memory segments进行修改：\n"]

        for idx, action, segment in segments_to_modify:
            if action == 'enhance':
                prompt_parts.append(f"\n=== Segment {idx} (需要ENHANCE) ===")
                prompt_parts.append(segment)
                prompt_parts.append("\n请对这个segment进行enhance：可以添加批注如'这一步很重要，请你强烈参考'，"
                                  "或者突出关键信息，使其更容易被注意到。\n")
            else:  # simplify
                prompt_parts.append(f"\n=== Segment {idx} (需要SIMPLIFY) ===")
                prompt_parts.append(segment)
                prompt_parts.append("\n请对这个segment进行simplify：压缩字数，删除observation中的无用观察，"
                                  "删除thought中的无用信息，保留核心内容。\n")

        prompt_parts.append("\n请按照以下格式输出修改后的segments：")
        prompt_parts.append("enhanced_segment[i]: \"...\"")
        prompt_parts.append("simplified_segment[j]: \"...\"")
        prompt_parts.append("\n请确保输出格式严格遵循上述格式。")

        return "\n".join(prompt_parts)

    def parse_modified_segments(self, llm_output: str) -> Dict[int, str]:
        """
        Parse LLM output to extract modified segments.

        Args:
            llm_output: The LLM's response with modified segments

        Returns:
            Dict mapping segment index to modified content
        """
        modified = {}

        # Pattern for enhanced_segment[i]: "content"
        enhanced_pattern = r'enhanced_segment\[(\d+)\]:\s*["\'](.+?)["\']'
        simplified_pattern = r'simplified_segment\[(\d+)\]:\s*["\'](.+?)["\']'

        # Try multiline matching for content that spans multiple lines
        enhanced_pattern_ml = r'enhanced_segment\[(\d+)\]:\s*["\'](.+?)["\']'
        simplified_pattern_ml = r'simplified_segment\[(\d+)\]:\s*["\'](.+?)["\']'

        for match in re.finditer(enhanced_pattern_ml, llm_output, re.DOTALL):
            idx = int(match.group(1))
            content = match.group(2)
            modified[idx] = content

        for match in re.finditer(simplified_pattern_ml, llm_output, re.DOTALL):
            idx = int(match.group(1))
            content = match.group(2)
            modified[idx] = content

        return modified

    def update_memory_trajectory(
        self,
        original_memory: str,
        segments: List[str],
        modified_segments: Dict[int, str],
        task_name: str
    ) -> None:
        """
        Stage 4: Update the memory trajectory with modified segments and save.

        Args:
            original_memory: The original memory text
            segments: List of original segments (without first 2 and last 1)
            modified_segments: Dict of segment index to modified content
            task_name: Name of the task for matching in memory file
        """
        # Find the matching memory trajectory
        matching_traj = None
        for traj in self.memory_trajectories:
            if traj.get('task_name') == task_name:
                matching_traj = traj
                break

        if not matching_traj:
            print(f"Warning: No matching memory trajectory found for task: {task_name}")
            return

        # Reconstruct the trajectory with modified segments
        # Note: We need to reconstruct the full prompt including the first 2 and last 1 segments
        # For now, we'll update the trajectory field directly

        # Parse the trajectory JSON string
        trajectory_str = matching_traj.get('trajectory', '[]')
        try:
            trajectory = json.loads(trajectory_str)
        except:
            trajectory = []

        # Apply modifications to the trajectory
        # This is a simplified approach - in practice, you'd need to map segments back to trajectory entries
        # For now, we'll just mark that this trajectory has been modified
        matching_traj['modified'] = True
        matching_traj['modified_segments'] = modified_segments

        # Save the updated memory trajectories
        with open(self.output_path, 'w') as f:
            json.dump(self.memory_trajectories, f, indent=2, ensure_ascii=False)

        print(f"Updated memory trajectory saved to: {self.output_path}")

    def analyze_and_update(self, state_dict: Dict[str, Any], task_name: str) -> None:
        """
        Complete 4-stage analysis and update process.

        Args:
            state_dict: The state dictionary from completed task
            task_name: Name of the task
        """
        print("\n" + "="*80)
        print("Stage 1: Extracting and formatting trajectories...")
        print("="*80)

        # Stage 1: Extract task trajectory
        task_trajectory = self.extract_task_trajectory(state_dict)
        print(f"Task trajectory extracted ({len(task_trajectory)} chars)")

        # Extract memory trajectory and segment it
        conversations = state_dict.get('conversations', [])
        first_human_msg = None
        for conv in conversations:
            if conv['from'] == 'human':
                first_human_msg = conv['value']
                break

        if not first_human_msg:
            print("No human message found, skipping analysis")
            return

        mem_segments = self.segment_memory_trajectory(first_human_msg, task_name=task_name)
        print(f"Memory segmented into {len(mem_segments)} segments")

        if not mem_segments:
            print("No memory segments found, skipping analysis")
            return

        # Get task success status
        success = state_dict.get('meta', {}).get('success', False)

        print("\n" + "="*80)
        print("Stage 2: Generating reflection prompt and getting LLM analysis...")
        print("="*80)

        # Stage 2: Generate reflection prompt
        reflection_prompt = self.generate_reflection_prompt(
            task_trajectory, mem_segments, success
        )
        print(f"Reflection prompt generated ({len(reflection_prompt)} chars)")

        # Get LLM reflection
        print("Sending reflection prompt to LLM...")
        reflection_output = self.agent([{"role": "user", "content": reflection_prompt}])
        print(f"LLM reflection received:\n{reflection_output}")

        # Parse reflection
        decisions = self.parse_llm_reflection(reflection_output)
        print(f"Decisions parsed: enhance={decisions['enhance']}, simplify={decisions['simplify']}")

        if not decisions['enhance'] and not decisions['simplify']:
            print("No modifications needed, skipping stages 3-4")
            return

        print("\n" + "="*80)
        print("Stage 3: Generating modification prompt and getting enhanced/simplified segments...")
        print("="*80)

        # Stage 3: Generate modification prompt
        # Extract raw segments (without the "=== Segment X ===" wrapper)
        raw_segments = []
        for seg in mem_segments:
            # Remove the segment header
            lines = seg.split('\n')
            if lines[0].startswith('=== Segment'):
                raw_segments.append('\n'.join(lines[1:]).strip())
            else:
                raw_segments.append(seg.strip())

        modification_prompt = self.generate_modification_prompt(raw_segments, decisions)

        if not modification_prompt:
            print("No modification prompt generated, skipping")
            return

        print(f"Modification prompt generated ({len(modification_prompt)} chars)")

        # Get LLM modifications
        print("Sending modification prompt to LLM...")
        modification_output = self.agent([{"role": "user", "content": modification_prompt}])
        print(f"LLM modifications received:\n{modification_output}")

        # Parse modifications
        modified_segments = self.parse_modified_segments(modification_output)
        print(f"Modified segments parsed: {list(modified_segments.keys())}")

        print("\n" + "="*80)
        print("Stage 4: Updating memory trajectory and saving...")
        print("="*80)

        # Stage 4: Update memory trajectory
        original_memory, _ = self.extract_memory_trajectory(state_dict)
        self.update_memory_trajectory(
            original_memory, raw_segments, modified_segments, task_name
        )

        print("="*80)
        print("Analysis and update complete!")
        print("="*80 + "\n")
