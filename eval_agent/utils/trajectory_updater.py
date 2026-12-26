

"""
Trajectory updater for memory trajectory modification based on task execution results.
"""
import json
import os
import re
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
from eval_agent.utils.prompt_segmentation import segment_prompt

MEMORY_SIMPLEST_FILENAME = "simplest_mem.json"
MEMORY_SIMPLIFIED_SEGMENTS_FILENAME = "simplified_segments.json"


def _normalize_task_name(task_name: Optional[str]) -> str:
    if not task_name:
        return ""
    normalized = task_name.strip().lower().rstrip(".")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _resolve_prompt_domain(task_name: Optional[str]) -> str:
    normalized = _normalize_task_name(task_name)
    if "sciworld" in normalized:
        return "sciworld"
    return "alfworld"


def get_memory_simplest_path(memory_path: str) -> str:
    base_dir = os.path.dirname(os.path.abspath(memory_path))
    return os.path.join(base_dir, MEMORY_SIMPLEST_FILENAME)


def get_memory_simplified_segments_path(memory_path: str) -> str:
    base_dir = os.path.dirname(os.path.abspath(memory_path))
    return os.path.join(base_dir, MEMORY_SIMPLIFIED_SEGMENTS_FILENAME)


def _load_memory_simplest(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    except json.JSONDecodeError:
        return []

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        items = data.get("items")
        if isinstance(items, list):
            return items
        return [value for value in data.values() if isinstance(value, dict)]
    return []


def _write_memory_simplest(path: str, entries: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)


def _build_memory_segment_record_key(
    task_id: Optional[str],
    task_name: Optional[str] = None,
) -> Optional[str]:
    if task_id:
        row_match = re.match(r'^(r\d+)_c\d+_t.+$', task_id.strip())
        if row_match:
            return f"row:{row_match.group(1)}"

    normalized_task_name = _normalize_task_name(task_name)
    if normalized_task_name:
        return f"task:{normalized_task_name}"

    if task_id:
        return f"id:{task_id.strip()}"

    return None


def _load_memory_simplified_segments(path: str) -> Dict[str, Dict[str, Any]]:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}

    if isinstance(data, dict):
        records = data.get("records")
        if isinstance(records, dict):
            return {str(key): value for key, value in records.items() if isinstance(value, dict)}
        return {str(key): value for key, value in data.items() if isinstance(value, dict)}

    return {}


def _write_memory_simplified_segments(path: str, records: Dict[str, Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({"records": records}, f, indent=2, ensure_ascii=False)


def get_recorded_simplified_segment_indices(
    path: str,
    task_id: Optional[str],
    task_name: Optional[str] = None,
) -> List[int]:
    key = _build_memory_segment_record_key(task_id, task_name)
    if not key:
        return []

    records = _load_memory_simplified_segments(path)
    entry = records.get(key, {})
    indices = entry.get("simplified_segment_indices", [])
    if not isinstance(indices, list):
        return []

    valid_indices = []
    for idx in indices:
        try:
            valid_indices.append(int(idx))
        except (TypeError, ValueError):
            continue

    return list(dict.fromkeys(valid_indices))


def record_simplified_segment_indices(
    path: str,
    task_id: Optional[str],
    indices: List[int],
    task_name: Optional[str] = None,
) -> bool:
    key = _build_memory_segment_record_key(task_id, task_name)
    if not key or not indices:
        return False

    cleaned_indices: List[int] = []
    for idx in indices:
        try:
            cleaned_indices.append(int(idx))
        except (TypeError, ValueError):
            continue

    cleaned_indices = list(dict.fromkeys(cleaned_indices))
    if not cleaned_indices:
        return False

    records = _load_memory_simplified_segments(path)
    existing_entry = records.get(key, {})
    existing_indices = existing_entry.get("simplified_segment_indices", [])
    if not isinstance(existing_indices, list):
        existing_indices = []

    merged_indices: List[int] = []
    for idx in existing_indices + cleaned_indices:
        try:
            idx_int = int(idx)
        except (TypeError, ValueError):
            continue
        if idx_int not in merged_indices:
            merged_indices.append(idx_int)

    now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    updated_entry: Dict[str, Any] = {
        "simplified_segment_indices": merged_indices,
        "last_seen": now,
    }
    if "recorded_at" in existing_entry:
        updated_entry["recorded_at"] = existing_entry["recorded_at"]
    else:
        updated_entry["recorded_at"] = now
    if task_id:
        updated_entry["last_task_id"] = task_id
    if task_name:
        updated_entry["task_name"] = task_name

    records[key] = updated_entry
    _write_memory_simplified_segments(path, records)
    return True


def is_memory_simplest(path: str, task_name: Optional[str]) -> bool:
    normalized_target = _normalize_task_name(task_name)
    if not normalized_target:
        return False
    entries = _load_memory_simplest(path)
    for entry in entries:
        if isinstance(entry, dict):
            entry_name = entry.get("task_name", "")
            if _normalize_task_name(entry_name) == normalized_target:
                return bool(entry.get("simplest", True))
        elif isinstance(entry, str):
            if _normalize_task_name(entry) == normalized_target:
                return True
    return False


def record_memory_simplest(
    path: str,
    task_name: Optional[str],
    task_id: Optional[str] = None,
    reason: str = "segment_indices_empty"
) -> bool:
    normalized_target = _normalize_task_name(task_name)
    if not normalized_target:
        return False

    entries = _load_memory_simplest(path)
    now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    for idx, entry in enumerate(entries):
        if isinstance(entry, dict):
            entry_name = entry.get("task_name", "")
            if _normalize_task_name(entry_name) == normalized_target:
                entry["simplest"] = True
                entry["last_seen"] = now
                if reason and "reason" not in entry:
                    entry["reason"] = reason
                if task_id:
                    if isinstance(entry.get("task_ids"), list):
                        if task_id not in entry["task_ids"]:
                            entry["task_ids"].append(task_id)
                    elif entry.get("task_id") and entry.get("task_id") != task_id:
                        entry["task_ids"] = sorted({entry.get("task_id"), task_id})
                        entry.pop("task_id", None)
                    elif "task_id" not in entry:
                        entry["task_id"] = task_id
                entries[idx] = entry
                _write_memory_simplest(path, entries)
                return True
        elif isinstance(entry, str):
            if _normalize_task_name(entry) == normalized_target:
                entries[idx] = {
                    "task_name": task_name,
                    "simplest": True,
                    "reason": reason,
                    "recorded_at": now,
                    "last_seen": now,
                    "task_id": task_id,
                }
                _write_memory_simplest(path, entries)
                return True

    new_entry = {
        "task_name": task_name,
        "simplest": True,
        "reason": reason,
        "recorded_at": now,
        "last_seen": now,
    }
    if task_id:
        new_entry["task_id"] = task_id
    entries.append(new_entry)
    _write_memory_simplest(path, entries)
    return True


def extract_task_description(conversations: List[Dict[str, str]]) -> str:
    """
    Extract task description from conversations.
    Looks for "Your task is to:" pattern in the first human message.

    Args:
        conversations: List of conversation dicts with "from" and "value" keys

    Returns:
        Task description string, or empty string if not found
    """
    if not conversations:
        return ""

    # Get the first human message
    first_human_msg = None
    for conv in conversations:
        if conv.get("from") == "human":
            first_human_msg = conv.get("value", "")
            break

    if not first_human_msg:
        return ""

    # Find "Your task is to:" pattern
    task_marker = "Your task is to:"
    idx = first_human_msg.find(task_marker)

    if idx == -1:
        return ""

    # Extract task description (from marker to the end of sentence or next marker)
    task_start = idx + len(task_marker)
    task_text = first_human_msg[task_start:].strip()

    # Find the end of the task description (usually ends with a period or newline)
    end_markers = [". [/INST]", ".\n", ". ", "[/INST]"]
    min_end = len(task_text)

    for marker in end_markers:
        marker_idx = task_text.find(marker)
        if marker_idx != -1 and marker_idx < min_end:
            min_end = marker_idx + (1 if marker.startswith(".") else 0)

    task_description = task_text[:min_end].strip()

    return task_description


def extract_task_trajectory(conversations: List[Dict[str, str]]) -> str:
    """
    Extract task trajectory from conversations, removing content before "You are in the middle of a room."

    Args:
        conversations: List of conversation dicts with "from" and "value" keys

    Returns:
        Formatted task trajectory text
    """
    if not conversations:
        return ""

    # Get the first human message
    first_human_msg = None
    for conv in conversations:
        if conv.get("from") == "human":
            first_human_msg = conv.get("value", "")
            break

    if not first_human_msg:
        return ""

    # Find "You are in the middle of a room." and remove everything before it
    marker = "You are in the middle of a room."
    idx = first_human_msg.find(marker)

    if idx != -1:
        first_human_msg = first_human_msg[idx:]

    # Format the conversations
    result = []
    result.append(f"[Task Trajectory]\n")
    result.append(f"Initial observation: {first_human_msg}\n")

    # Add the rest of the conversation
    for i, conv in enumerate(conversations[1:], 1):
        role = "Environment" if conv.get("from") == "human" else "Agent"
        content = conv.get("value", "")
        result.append(f"\n{role}: {content}")

    return "\n".join(result)


def extract_memory_trajectory(first_human_value: str) -> str:
    """
    Extract the complete memory trajectory from the first human message.

    Args:
        first_human_value: The value of the first "from": "human" message

    Returns:
        The complete memory trajectory text
    """
    marker = "Here is a relevant example from memory that may help you solve similar tasks:\n\n"
    idx = first_human_value.find(marker)

    if idx == -1:
        return ""

    # Extract everything after the marker
    memory_start = idx + len(marker)

    # Find where the memory ends (usually at "<s>\n\n---" marking the current task)
    memory_text = first_human_value[memory_start:]

    # Find the last occurrence of "<s>\n\n---" which marks the end of memory
    final_marker = "<s>\n\n---"
    final_idx = memory_text.find(final_marker)

    if final_idx != -1:
        memory_text = memory_text[:final_idx]

    return memory_text


def extract_agent_action_trajectory(conversations: List[Dict[str, str]]) -> str:
    """
    Extract agent action trajectory by removing the expert trajectory part from conversations.
    This is the original interaction trajectory without the memory example.

    Args:
        conversations: List of conversation dicts with "from" and "value" keys

    Returns:
        Formatted agent action trajectory text without expert trajectory
    """
    if not conversations:
        return ""

    # Get the first human message
    first_human_msg = None
    for conv in conversations:
        if conv.get("from") == "human":
            first_human_msg = conv.get("value", "")
            break

    if not first_human_msg:
        return ""

    # Remove the expert trajectory part
    # Find the marker that indicates where expert trajectory starts
    expert_marker = "Here is a relevant example from memory that may help you solve similar tasks:"
    expert_idx = first_human_msg.find(expert_marker)

    if expert_idx != -1:
        # Try multiple possible end markers
        end_markers = [
            "\n\n---\n\nNow, it's your turn and here is the task.",
            "\n---\n\nNow, it's your turn and here is the task.",
            "\n\n---\n\n",
            "\n---\n",
            "---\n\nNow, it's your turn"
        ]

        end_idx = -1
        matched_marker = None

        for marker in end_markers:
            idx = first_human_msg.find(marker, expert_idx)
            if idx != -1:
                end_idx = idx
                matched_marker = marker
                break

        if end_idx != -1:
            # Remove the expert trajectory section (including the end marker)
            first_human_msg = first_human_msg[:expert_idx] + first_human_msg[end_idx + len(matched_marker):]
        else:
            # Fallback: if no end marker found, try to find the next occurrence of "You are in the middle of a room."
            # which typically marks the start of the actual task
            task_start_marker = "You are in the middle of a room."
            task_start_idx = first_human_msg.find(task_start_marker, expert_idx)
            if task_start_idx != -1:
                # Remove everything from expert_marker to just before task_start_marker
                first_human_msg = first_human_msg[:expert_idx] + first_human_msg[task_start_idx:]

    # Remove everything before the actual task observation.
    task_start_marker = "You are in the middle of a room."
    task_start_idx = first_human_msg.find(task_start_marker)
    if task_start_idx != -1:
        first_human_msg = first_human_msg[task_start_idx:]

    # Format the conversations
    result = []
    result.append(f"[Agent Action Trajectory]\n")
    result.append(f"{first_human_msg}\n")

    # Add the rest of the conversation
    for i, conv in enumerate(conversations[1:], 1):
        role = "Human" if conv.get("from") == "human" else "Assistant"
        content = conv.get("value", "")
        result.append(f"\n{role}: {content}")

    return "\n".join(result)


def _strip_sciworld_agent_trajectory_preamble(agent_trajectory: str) -> str:
    """Remove the fixed SciWorld instruction preamble from the agent trajectory."""
    if not agent_trajectory:
        return agent_trajectory

    cleaned = re.sub(
        r'(You are a helpful assistant to do some scientific experiment in an environment.*?'
        r'Thought:\s*<your thoughts>\s*Action:\s*<your next action>\s*)',
        '',
        agent_trajectory,
        count=1,
        flags=re.DOTALL,
    )

    return cleaned.strip()


def extract_expert_trajectory_for_analysis(first_human_value: str) -> str:
    """
    Extract the expert trajectory (successful memory trajectory) for failure analysis.
    This extracts content between "Here is a relevant example..." and "\n\n---\n\nNow, it's your turn..."

    Args:
        first_human_value: The value of the first "from": "human" message

    Returns:
        The expert trajectory text formatted for analysis
    """
    marker = "Here is a relevant example from memory that may help you solve similar tasks:\n\n"
    idx = first_human_value.find(marker)

    if idx == -1:
        return ""

    # Extract everything after the marker
    expert_start = idx + len(marker)

    # Find where the expert trajectory ends
    end_marker = "\n\n---\n\nNow, it's your turn and here is the task."
    end_idx = first_human_value.find(end_marker, expert_start)

    if end_idx != -1:
        expert_text = first_human_value[expert_start:end_idx]
    else:
        # Fallback: try alternative end marker
        alt_end_marker = "<s>\n\n---"
        alt_end_idx = first_human_value.find(alt_end_marker, expert_start)
        if alt_end_idx != -1:
            expert_text = first_human_value[expert_start:alt_end_idx]
        else:
            expert_text = first_human_value[expert_start:]

    return expert_text


def segment_memory_trajectory(
    first_human_value: str,
    task_name: str = "alfworld",
) -> Tuple[List[str], str]:
    """
    Segment the memory trajectory using prompt_segmentation.py.
    Remove first 3 and last 1 segments, renumber from 0.

    Args:
        first_human_value: The value of the first "from": "human" message
        task_name: Task/domain name for selecting segmentation strategy

    Returns:
        Tuple of (list of segment texts, formatted segment text for LLM)
    """
    # Use the segment_prompt function from prompt_segmentation
    segments = segment_prompt(first_human_value, task_name=task_name)

    # Remove first 3 and last 1 segments
    if len(segments) > 4:
        filtered_segments = segments[3:-1]
    else:
        filtered_segments = segments

    # Format for LLM
    formatted_text = "[Memory Trajectory Segments]\n\n"
    for i, seg in enumerate(filtered_segments):
        formatted_text += f"=== Segment {i} ===\n{seg}\n\n"

    return filtered_segments, formatted_text


def build_success_analysis_prompt(
    agent_trajectory: str,
    expert_trajectory_segments: List[str],
    task_name: str = "alfworld",
) -> str:
    """
    Build the Semantic Reflector prompt for successful tasks.
    This analyzes which expert segments are redundant given the successful agent trajectory.

    Args:
        agent_trajectory: The agent's successful action trajectory
        expert_trajectory_segments: List of expert trajectory segments
        task_name: Task/domain name for selecting prompt style

    Returns:
        The complete Semantic Reflector prompt
    """
    # Format expert trajectory segments
    expert_segments_text = "[Successful Memory Trajectory (Expert Trajectory)]\nReminder: segment indices start from 0, not 1.\n\n"
    for i, segment in enumerate(expert_trajectory_segments):
        # Strip tags for display
        segment_text = segment.strip()
        if segment_text.startswith('<s>'):
            segment_text = segment_text[3:].lstrip()
        if segment_text.endswith('</s>'):
            segment_text = segment_text[:-4].rstrip()
        expert_segments_text += f"=== Segment {i} ===\nsegment[{i}]: {segment_text}\n\n"

    # expert_segments_text += "Reminder: segment indices start from 0, not 1.\n"

    prompt_domain = _resolve_prompt_domain(task_name)

    if prompt_domain == "sciworld":
        prompt = f"""{expert_segments_text}

*Task Description*

You are given one successfully completed ScienceWorld reference trajectory:
- Successful Memory Trajectory (Expert Trajectory): segmented into multiple contiguous Observation/Thought/Action blocks.

The trajectory will be used as memory for in-context learning (ICL), to help an LLM solve similar tasks.

Your goal is to identify segments that can be removed or compressed for memory simplification, without harming future policy learning.

*Selection Criteria*
A segment should be selected if it satisfies EITHER:

1) General low-value segment candidates:
- not a key step / not a critical subgoal transition
- Does not change the environment state meaningfully
- Repeats previous actions, observations, or reasoning
- low reference value for future policy learning
- and has at least some compression space

2) Observation-heavy redundant candidates:
- Observation contains a large amount of details/objects that are useless for the current task.
- Most of the observation content is not relevant to decision-making

*Global Constraints*
- Segment[0] MUST NEVER be included
- Include ALL segments that satisfy the above criteria (do not omit any)
- Empty output is allowed.

*Output Format (strict)*
Segment Indices: [<i>, <j>, <k>]

*Notes*
- If no segments satisfy a condition, output empty lists:
Segment Indices: []
"""
    else:
        prompt = f"""{agent_trajectory}

{expert_segments_text}

Task Description

You are given two trajectories for the same successfully completed household task:

- Agent Action Trajectory: a step-by-step interaction sequence produced by an agent that successfully completes the task.
- Successful Memory Trajectory (Expert Trajectory): a reference trajectory segmented into multiple segments, where each segment represents a contiguous Thought–Action block.

Both trajectories lead to successful task completion.

Redundancy Analysis Objective

Your goal is to identify redundant segments in the Successful Memory Trajectory (Expert Trajectory) by evaluating their necessity and instructional value relative to the Agent Action Trajectory.

Global Constraint
- Segment[0] MUST NEVER be included in the Redundant Segments list, regardless of its content or apparent redundancy.
- It is VALID that no segments are redundant.
  - In this case, you can output:
    [Redundant Segments]
    Segment Indices: []

A segment (or a set of tightly coupled segments) is considered REDUNDANT if and only if:
- Removing this/these segments would NOT prevent the task from being successfully completed, and
- The segment does NOT correspond to a necessary subgoal, state transition, or decision point required to achieve the final task objective, and
- When compared with the Agent Action Trajectory, the segment provides LOW reference value for helping the agent learn an effective policy.

Analysis Procedure

To perform the redundancy analysis, you must:
1. Decompose the task into its minimal set of required subgoals and necessary steps.
2. For each segment in the Expert Trajectory, conduct a counterfactual evaluation by asking:
   "If this/these segments were removed, would the remaining trajectory still be sufficient to reach the final task goal?"
3. Based on both task necessity and comparative instructional value, identify all segments that satisfy the redundancy criteria defined above.

STRICT OUTPUT FORMAT

The output MUST strictly follow the format below.
Do NOT add explanations outside this structure.

[Task Decomposition]
- Required Subgoal 1: <description>
- Required Subgoal 2: <description>
- ...

[Redundant Segments]
Segment Indices: [<i>, <j>, <k>]

[Justification]
Segment <i>: <concise reason why this segment is redundant>
Segment <j>: <concise reason why this segment is redundant>
Segment <k>: <concise reason why this segment is redundant>
"""

    return prompt


def parse_success_analysis_response(response: str) -> List[int]:
    """
    Parse the LLM's redundancy analysis response to extract Segment Indices.

    Args:
        response: The LLM's response text

    Returns:
        List of redundant segment indices.
    """
    redundant_indices: List[int] = []

    # Current expected format is one line, but we merge all occurrences for robustness.
    segment_matches = re.findall(r'(?im)^\s*Segment Indices:\s*\[([^\]]*)\]', response)
    for match in segment_matches:
        numbers = re.findall(r'\d+', match)
        redundant_indices.extend(int(n) for n in numbers)

    redundant_indices = list(dict.fromkeys(redundant_indices))

    return redundant_indices

def build_analysis_prompt(attention_scores: Dict[int, float], success: bool) -> Tuple[str, List[int]]:
    """
    Build a legacy analysis prompt to select 3 segments based on attention scores.
    NOTE: This function is kept for backward compatibility but is deprecated for success cases.
    Use build_success_analysis_prompt for successful tasks instead.

    Args:
        attention_scores: Dict mapping segment index to max attention score
        success: Whether the task succeeded

    Returns:
        Tuple of (prompt string, list of selected segment indices)
    """
    # Sort segments by attention score
    sorted_segments = sorted(attention_scores.items(), key=lambda x: x[1])

    # Select 3 segments based on success/failure
    if success:
        # For success: select 3 segments with LOWEST scores
        selected_segments = sorted_segments[:3]
        task_description = "The task execution was SUCCESSFUL.\n\nBased on the attention scores below, these 3 segments received the LEAST attention during task execution and should be simplified to reduce unnecessary information."
    else:
        # For failure: select 3 segments with HIGHEST scores
        selected_segments = sorted_segments[-3:]
        task_description = "The task execution FAILED.\n\nBased the attention scores below, these 3 segments received the MOST attention during task execution and contain critical steps that should be STRONGLY emphasized."

    # Build prompt with only selected segments
    prompt = """
[Attention Scores]
Below are the attention scores for the selected segments:

"""

    for idx, score in selected_segments:
        prompt += f"segment[{idx}]: {score:.2f}\n"

    prompt += f"\n{task_description}\n\n"

    if success:
        prompt += """Output format: [simplify] segment[i]

For example:
[simplify] segment[7]
[simplify] segment[4]
[simplify] segment[0]
"""
    else:
        prompt += """Output format: [enhance] segment[i]

For example:
[enhance] segment[3]
[enhance] segment[7]
[enhance] segment[9]
"""

    # Extract selected indices
    selected_indices = [idx for idx, _ in selected_segments]

    return prompt, selected_indices


def build_success_modification_prompt(
    segments: List[str],
    redundant_indices: List[int],
    max_attention_scores: Dict[int, float],
    avg_attention_scores: Dict[int, float],
    redundancy_analysis: str,
    task_name: str = "alfworld",
    task_id: Optional[str] = None,
    memory_path: Optional[str] = None,
) -> str:
    """
    Build the Attention-Guided Refiner prompt for successful tasks.
    This identifies segments that are both redundant and have low attention scores for simplification.

    Args:
        segments: List of all segment texts
        redundant_indices: Indices of segments identified as redundant
        max_attention_scores: Dict mapping segment index to max attention score across all steps
        avg_attention_scores: Dict mapping segment index to average attention score across all steps
        redundancy_analysis: The full redundancy analysis response from LLM
        task_name: Task/domain name for selecting prompt style
        task_id: Optional run id used to persist per-memory simplified segment indices
        memory_path: Optional memory file path used to locate the persistence file

    Returns:
        The complete Attention-Guided Refiner prompt
    """
    # Helper function to strip <s> and </s> tags
    def strip_tags(text: str) -> str:
        """Remove <s> and </s> tags from the beginning and end of text."""
        text = text.strip()
        if text.startswith('<s>'):
            text = text[3:].lstrip()
        if text.endswith('</s>'):
            text = text[:-4].rstrip()
        return text

    # Build attention score section
    attention_section = "[Attention Score Analysis]\n\n"
    attention_section += "For each segment, we calculated:\n"
    attention_section += "- max_attention_score: maximum attention value across all steps\n"
    attention_section += "- avg_attention_score: average attention value across all steps\n\n"

    for i in range(len(segments)):
        max_score = max_attention_scores.get(i, 0.0)
        avg_score = avg_attention_scores.get(i, 0.0)
        attention_section += f"=== Segment {i} ===\n"
        attention_section += f"max_attention_score[{i}]: {max_score:.4f}\n"
        attention_section += f"avg_attention_score[{i}]: {avg_score:.4f}\n"
        attention_section += f"segment[{i}]: {strip_tags(segments[i]) if i < len(segments) else 'N/A'}\n\n"

    max_attention_score_values = [max_attention_scores.get(i, 0.0) for i in range(len(segments))]
    if max_attention_score_values:
        sorted_scores = sorted(max_attention_score_values)
        mid = len(sorted_scores) // 2
        if len(sorted_scores) % 2 == 0:
            median_max_attention_score = (sorted_scores[mid - 1] + sorted_scores[mid]) / 2
        else:
            median_max_attention_score = sorted_scores[mid]
    else:
        median_max_attention_score = 0.0
    attention_section += f"\nmedian_max_attention_score: {median_max_attention_score:.4f}\n"

    valid_redundant_indices = list(dict.fromkeys(
        idx for idx in redundant_indices if 0 <= idx < len(segments)
    ))
    delete_or_simplify_indices: List[int] = []
    for idx in valid_redundant_indices:
        max_score = max_attention_scores.get(idx, 0.0)
        avg_score = avg_attention_scores.get(idx, 0.0)
        attention_ratio = max_score / avg_score if avg_score > 0 else float("inf")
        if max_score < 3 * median_max_attention_score and attention_ratio < 7:
            delete_or_simplify_indices.append(idx)

    prompt_domain = _resolve_prompt_domain(task_name)

    if prompt_domain == "sciworld":
        candidates = list(dict.fromkeys(idx for idx in redundant_indices if 0 <= idx < len(segments)))
        already_simplified_indices: List[int] = []
        if memory_path:
            already_simplified_indices = get_recorded_simplified_segment_indices(
                get_memory_simplified_segments_path(memory_path),
                task_id=task_id,
                task_name=task_name,
            )
        already_simplified_set = set(already_simplified_indices)
        remaining_candidates = [
            idx for idx in candidates
            if idx not in already_simplified_set
        ]

        global_max_attention = max(max_attention_score_values) if max_attention_score_values else 0.0
        capped_global_max_attention = min(global_max_attention, 1500.0)
        low_attention_threshold = capped_global_max_attention * 0.25

        final_indices = [
            idx for idx in remaining_candidates
            if max_attention_scores.get(idx, 0.0) > low_attention_threshold
        ]
        if len(final_indices) > 3:
            final_indices = sorted(
                final_indices,
                key=lambda idx: (max_attention_scores.get(idx, 0.0), idx),
            )[:3]

        expert_trajectory_text = "[Successful Memory Trajectory (Expert Trajectory)]\n\n"
        for i in range(len(segments)):
            expert_trajectory_text += f"=== Segment {i} ===\n"
            expert_trajectory_text += f"segment[{i}]: {strip_tags(segments[i]) if i < len(segments) else 'N/A'}\n\n"

        filtered_segments_text = ""
        for idx in final_indices:
            filtered_segments_text += f"=== Segment {idx} ===\n"
            filtered_segments_text += f"segment[{idx}]: {strip_tags(segments[idx])}\n\n"

        if not filtered_segments_text:
            filtered_segments_text = "(No segment selected for simplification.)\n"

        prompt = f"""{expert_trajectory_text}

[Segments To Simplify]
{filtered_segments_text}

[Task Description]
You are editing ScienceWorld memory segments.
Simplify ONLY the provided segments using the Successful Memory Trajectory context above.

[Allowed Operation]
Only one operation is allowed: SIMPLIFY.

[Simplification Requirements]
- Keep the Observation/Thought/Action structure.
- Keep Action content EXACTLY unchanged (verbatim copy).
- Make each simplified segment clearly shorter while preserving core logic.
- In Observation, remove details/objects that are clearly irrelevant to the current task.
- Remove verbose, low-value details, while keeping information required to understand why the unchanged Action is taken.
- Do not add new entities, actions, or external information.
- When a segment’s Observation can be significantly simplified by removing many irrelevant objects or details, keep the Thought of that segment unchanged as much as possible.

[OUTPUT FORMAT — STRICT]
- If there are no provided segments to simplify, output exactly:
No segment that needs to be simplified

- Otherwise, for each segment output:
simplified_segment[SEGMENT_ID]: <simplified segment content with Observation/Thought/Action>

Formatting rules:
- Do NOT use quotation marks.
- Do NOT output anything other than simplified_segment lines or the single no-op line above.

example:
simplified_segment[7]: [INST] Observation: This room is called the bathroom. In it, you see: 
	the agent
	unknown substance B [/INST] Thought: I've confirmed the location of unknown substance B and should pick it up.
Action: pick up unknown substance B
"""
    else:
        # Build the prompt
        prompt = f"""=== Redundancy Analysis Result ===

{redundancy_analysis}

==================================================

{attention_section}

==================================================

[Task Description]

You are given:
1. The redundancy analysis identifying segments in the Expert Trajectory that are redundant
2. The attention score distribution showing how much attention each segment received during task execution

Your task is to determine how redundant segments should be handled based on BOTH redundancy and attention evidence.
For each eligible segment, you may choose to SIMPLIFY, DELETE, or LEAVE UNCHANGED, following the rules below.

A segment may be SIMPLIFIED or DELETED only if:
- The segment was identified as redundant in the redundancy analysis, AND
- The segment satisfies: max_attention_score < 3 * median_max_attention_score AND max_attention_score / avg_attention_score < 7

--------------------------------------------------

[Allowed Operations]

You are allowed to perform exactly one of the following operations per segment:

1. SIMPLIFY  
Use this when the segment contains some residual instructional or structural value but is overly verbose.

2. DELETE  
Use this when the segment provides no meaningful instructional, structural, or retrieval value, and can be safely removed entirely.

3. NO ACTION  
Use this when the segment does not meet the criteria for simplification or deletion.

--------------------------------------------------

[Analysis Instructions]

Step 1: Use the precomputed eligible segments directly
Redundant Segment Indices: {valid_redundant_indices}
Precomputed Segment Indices satisfying both conditions
(max_attention_score < 3 * median_max_attention_score {median_max_attention_score:.4f} AND max_attention_score / avg_attention_score < 7):
{delete_or_simplify_indices}
You should apply either SIMPLIFY or DELETE to every segment in this precomputed list.
For segments not in this list, you MUST take NO ACTION.

Step 2: Choose an operation for each eligible segment
- SIMPLIFY  
  If the segment contains minimal but non-zero useful information.
- DELETE  
  If the segment provides no value and can be removed entirely.
If a segment is not in the precomputed list above, you MUST take NO ACTION.

[Simplification Constraints]
When performing SIMPLIFY, the modification MUST be limited to content compression:
- Remove unnecessary observations and verbose descriptions
- Keep only essential information (core action and minimal context)
- Preserve the Observation/Thought/Action structure
- Maintain executability and correctness

Step 3: Handle trajectory consistency after deletion

If you DELETE a segment and its removal causes the immediately following segment to have an Observation and/or Thought
that no longer matches the state implied by the previous Action, you MAY apply a corrective modification.

When applying such a modification, you MUST:
- Output the full segment, including Observation, Thought, and Action
- Modify ONLY the Observation and/or Thought as necessary to restore consistency
- Copy the Action verbatim from the original segment (no changes allowed)
- Ensure the modification is minimal and purely corrective

Output format:
modified_segment[SEGMENT_ID]: <full segment with Observation/Thought possibly modified; Action included verbatim and unchanged>


[Important Notes]

- Do NOT simplify or delete segments not listed in the precomputed segment list above
- Your simplification should make the segment shorter and more concise
- If NO segment is in precomputed segment list,
  you MUST perform NO ACTION and output accordingly

==================================================

[OUTPUT FORMAT — STRICT, NO DEVIATION]

First, provide your analysis:

[Analysis]
<Your reasoning about which segments are simplified, deleted, or left unchanged>

--------------------------------------------------

Then, output operations using ONLY the following formats:

Simplification:
simplified_segment[SEGMENT_ID]: <simplified segment content>

Deletion:
DELETE(segment[SEGMENT_ID])

Post-deletion observation fix:
modified_segment[SEGMENT_ID]: <modify the Observation and/or Thought, and keep the Action unchanged>

Example:
simplified_segment[3]: [INST] Observation: Cabinet open, mug inside. [/INST] Thought: Take mug. 
Action: take mug 1 from cabinet 2
DELETE(segment[5])
DELETE(segment[6])
modified_segment[7]: [INST] Observation: On the garbagecan 1, you see nothing. [/INST] Thought: The mug isn't in the garbage. I should continue my search for the mug.
Action: go to countertop 1

--------------------------------------------------

Case: No operation performed  
If no segment is simplified or deleted, output EXACTLY the following single line:

No segment that needs to be simplified

--------------------------------------------------
Formatting rules:
- Do NOT use quotation marks
- Preserve the Observation/Thought/Action structure from the original segment
- Do NOT output anything other than:
  [Analysis]
  simplified_segment[...]
  DELETE(segment[...])
  modified_segment[...]
==================================================
"""

    return prompt


def build_failure_analysis_prompt(
    agent_trajectory: str,
    expert_trajectory: str,
    task_name: str = "alfworld",
) -> str:
    """
    Build the Semantic Reflector prompt for failed tasks.
    This is used for failed tasks to identify the erroneous step and provide corrections.

    Args:
        agent_trajectory: The agent's action trajectory (without expert trajectory)
        expert_trajectory: The successful expert trajectory
        task_name: Task/domain name for selecting prompt style

    Returns:
        The complete Semantic Reflector prompt
    """
    prompt_domain = _resolve_prompt_domain(task_name)

    if prompt_domain == "sciworld":
        cleaned_agent_trajectory = _strip_sciworld_agent_trajectory_preamble(agent_trajectory)
        return f"""{cleaned_agent_trajectory}

[Successful Memory Trajectory (Expert Trajectory)]
{expert_trajectory}

*Task Description*

You are given two trajectories for the same ScienceWorld laboratory task:

- Agent Action Trajectory: a step-by-step sequence of Thought–Action pairs produced by an agent, which ultimately fails to complete the task.
- Successful Memory Trajectory (Expert Trajectory): a reference trajectory in which the task is successfully completed.

Your task is to perform a structured failure analysis by aligning the Agent Action Trajectory with the Expert Trajectory.

The objective is:

1. Construct an Optimal Trajectory based ONLY on the Expert Trajectory.
2. Identify the FIRST erroneous step in the Agent Action Trajectory via stepwise alignment with the Optimal Trajectory.
3. Provide the Corrected Step that the agent should have taken, strictly grounded in the Expert Trajectory.
4. Identify the step in the Expert Trajectory that corresponds to the Corrected Step, and output it as the Expert Trajectory Reference.

------------------------------------------------------------

Section 1 (MANDATORY): OPTIMAL TRAJECTORY CONSTRUCTION

Before performing any failure analysis, you MUST first construct an Optimal Trajectory.

Definition: 
The Optimal Trajectory is the minimal canonical execution sequence that:

- successfully completes the task
- contains no mistakes or redundant steps
- follows the true logical task order (not environment-specific details)

*Core Rule (CRITICAL)*
The Optimal Trajectory MUST be derived exclusively from the Successful Memory Trajectory (Expert Trajectory).

This means:
- The Optimal Trajectory should follow the exact action flow of the Successful Memory Trajectory (Expert Trajectory).
- The Optimal Trajectory should closely mirror the sequence of actions in the Expert Trajectory.
- The only permitted modification when constructing the Optimal Trajectory is removing task-specific or environment-specific details
- The Optimal Trajectory should be viewed as a cleaned and generalized version of the Expert Trajectory, not a newly reasoned solution.
- You MUST NOT use the Agent Action Trajectory as a reference for constructing the Optimal Trajectory. Because the Agent Action Trajectory represents a failed attempt and may contain incorrect reasoning or actions.

Output Requirement

The Optimal Trajectory represents the perfect reference execution.
All subsequent failure analysis MUST be performed exclusively relative to this trajectory.

Example:
- Step 1: Teleport to the workshop and locate the unknown substance T.
- Step 2: Pick up the unknown substance T and focus on it.
- Step 3: Connect the battery anode to the first wire (e.g., green wire terminal 1).
- Step 4: Connect the battery cathode to the second wire (e.g., red wire terminal 1).
- Step 5: Connect the other end of the first wire (green wire terminal 2) to a terminal of a light bulb (e.g., cathode).
- Step 6: Connect the other terminal of the light bulb (anode) to a third wire (e.g., orange wire terminal 2).
- Step 7: Connect terminal 1 of the unknown substance T to the second wire (e.g., red wire terminal 2).
- Step 8: Connect the other end of the third wire (green wire terminal 1) to terminal 2 of the unknown substance T.
- Step 9: Wait and observe if the light bulb turns on.
- Step 10: Move the unknown substance T to the green box if it is conductive (bulb on), or to the blue box if it is nonconductive (bulb off).

------------------------------------------------------------

Section 2: Erroneous Step Localization Objective

You must identify the FIRST erroneous step via sequential alignment.

The Erroneous Step is defined as:
- the earliest point where the agent’s thought or action deviates from the Optimal Trajectory.
Only the first deviation may be selected.

Erroneous Step localization must be performed through sequential alignment.

Procedure
- Start from Step 1 of the Optimal Trajectory.
- Check whether the agent correctly completes this step.
- If correct, move to the next step.
- Stop when the first mismatch between the agent behavior and the required next step appears.

This step is the Erroneous Step.

Key Principle
After completing Step i, the agent should attempt Step i+1.
Any thought, action, or decision that does not aim to complete Step i+1 is considered a deviation.

A step is also a Erroneous Step if the agent makes a critical mistake that prevents task success, including:
- a key misjudgment that blocks a viable path to completion
- violating a required output format so the environment cannot interpret the response

If, after performing the stepwise alignment procedure, you cannot determine the exact step at which the first deviation occurs, or you have no clear idea about the failure reason, you MUST skip the full failure analysis and output exactly:

[Object not found]

This is the only allowed alternative to the STRICT OUTPUT FORMAT below.

------------------------------------------------------------

Section 3: Corrected Step And Expert Trajectory Reference

The Corrected Step represents the exact action the agent SHOULD have taken at the failure point to remain consistent with the Optimal Trajectory.

The Expert Trajectory Reference Thought–Action pair MUST be the step in the Expert Trajectory that corresponds to, or most directly informs, the Corrected Step.

------------------------------------------------------------

STRICT OUTPUT FORMAT (NO DEVIATION)

Your output MUST strictly follow the format below.
Do NOT add, remove, or reorder sections.
If the Special Case applies, output ONLY: Object not found.

[Optimal Trajectory]
- Step 1: <description>
- Step 2: <description>
- ...

[Step-by-Step Failure Reasoning]
<Sequential comparison between the agent trajectory and the Optimal Trajectory,
ending exactly at the first detected deviation>

[Erroneous Step]
Thought: <original agent thought>
Action: <original agent action>

Failure Reason:
<Why this step violates the Optimal Trajectory and what should have happened instead>

[Corrected Step]
Correct Thought: <thought aligned with the Optimal Trajectory>
Correct Action: <action aligned with the Optimal Trajectory>

[Expert Trajectory Reference]
Referenced Thought: <expert thought>
Referenced Action: <expert action>
"""

    prompt = f"""{agent_trajectory}

[Successful Memory Trajectory (Expert Trajectory)]
{expert_trajectory}

*Task Description*

You are given two trajectories for the same household task:

- Agent Action Trajectory: a step-by-step sequence of Thought–Action pairs produced by an agent, which ultimately fails to complete the task.
- Successful Memory Trajectory (Expert Trajectory): a reference trajectory in which the task is successfully completed.

Your task is to perform a structured failure analysis by aligning the Agent Action Trajectory with the Expert Trajectory.

The objective is:

1. Construct an Optimal Trajectory.
2. Identify the FIRST erroneous step in the Agent Action Trajectory via stepwise alignment with the Optimal Trajectory.
3. Provide the Corrected Step that the agent should have taken.
4. Identify the step in the Expert Trajectory that corresponds to the Corrected Step, and output it as the Expert Trajectory Reference.

Important Notes About the Expert Trajectory

- The expert trajectory is successful and logically correct, but not necessarily optimal.
- The expert trajectory may contain redundant or environment-specific actions.
- The agent cannot hold more than one object at the same time.

You must treat the expert trajectory as a logical and procedural reference, not as a script to be copied verbatim.

------------------------------------------------------------

Section 1 (MANDATORY): OPTIMAL TRAJECTORY CONSTRUCTION

Before performing any failure analysis, you MUST first construct an Optimal Trajectory.

Definition: Optimal Trajectory

The Optimal Trajectory is the single canonical execution sequence that:

- Completes the task successfully
- Contains no mistakes
- Contains no unnecessary or redundant steps
- Reflects task logic and execution order, not environment-specific details

Construction Rules

The Optimal Trajectory MUST be primarily grounded in the Successful Memory Trajectory, but with the following transformations:

1. Remove Redundancy
   - Eliminate actions that are not strictly required for task completion
     (e.g., opening a fridge before a cooling action, opening a microwave before heating).

2. Abstract Environment-Specific Assumptions
   - Do NOT assume object locations from the expert’s environment apply to the agent’s environment.
   - Express steps in terms of intent (e.g., “locate a mug”) rather than fixed locations.

3. Preserve Logical Dependency
   - Steps must appear in the only logically valid order required to complete the task.
   - The trajectory must be minimal and sufficient.

Output Requirement

The Optimal Trajectory represents the perfect reference execution.
All subsequent failure analysis MUST be performed exclusively relative to this trajectory.

Example

- Step 1: Locate a mug by checking likely containers or surfaces until one is found.
- Step 2: Take the mug.
- Step 3: Go to the microwave.
- Step 4: Heat the mug.
- Step 5: Go to the coffee machine.
- Step 6: Put the heated mug on the coffee machine.

------------------------------------------------------------

Section 2: Erroneous Step Localization Objective

After constructing the Optimal Trajectory, your goal is to identify exactly one failure point in the Agent Action Trajectory.

Core Objective (Non-Negotiable)

You must identify the earliest and first step at which the agent’s thought or action deviates from the Optimal Trajectory.

This step is the only valid Erroneous Step.

Erroneous Step identification MUST be performed through a step-by-step alignment process.

Alignment Procedure (Required)

1. Start from Step 1 of the Optimal Trajectory.
2. Verify whether the agent correctly completes this step.
3. If correct, advance to the next step.
4. Continue sequentially until the first deviation occurs.
5. Immediately stop once a deviation is detected.

This step is the Erroneous Step.

Key Principle：
After completing Step i, the agent should attempt Step i+1.
Any thought, action, or decision that does not aim to complete Step i+1 is considered a deviation and Erroneous Step.

This includes (but is not limited to):

- Skipping ahead to later steps
- Introducing extra actions not required by the Optimal Trajectory (excluding unavoidable search actions), for example, taking objects that are not exactly required by the task specification.
- Violating the Timeliness Principle:

  Once Step i is completed for the first time,
  the agent’s immediately subsequent thought and action MUST aim to complete Step i+1.

  In particular:
  - After reaching a functionally relevant receptacle (e.g., sink, microwave, fridge), the agent MUST immediately perform the required operation (clean, heat, cool, put), and MUST NOT insert any unrelated thoughts or actions beforehand. Such as *opening a microwave or fridge before a heat/cool operation*, when such opening is not required for completing the task.

A step also qualifies as the Erroneous Step if:

- The agent makes a key misjudgment or incorrect decision at that point, and
- This error causes the agent to miss a viable path to task completion, and
- Correct behavior at this step would have led directly to success.

Irreversibility Rule

Once a deviation is detected, that step must be treated as the critical failure step — even if:

- The action is technically valid
- The action is reversible
- The agent could theoretically recover later

The first deviation overrides all downstream behavior.


SPECIAL CASE: OBJECT NOT FOUND

If the Agent Action Trajectory from start to end only consists of searching for the task target object
(including navigation/search actions) and the object is never found, you MUST skip the full failure analysis
and output exactly:

[Object not found]

This is the only allowed alternative to the STRICT OUTPUT FORMAT below.

------------------------------------------------------------

Section 3: EXPLICIT REASONING REQUIREMENT

You must explicitly output your reasoning process.

Reasoning Structure (Mandatory)

Your reasoning MUST:

- Compare the Agent Action Trajectory against the Optimal Trajectory step by step
- Clearly identify the exact completion moment of every step in Optimal Trajectory
- Clearly identify the exact moment of first deviation
- Justify why:
  - This step is the earliest possible deviation
  - The agent’s thought/action conflicts with what the Optimal Trajectory requires at that point

Once identified, you MUST explicitly state which step is the error.

------------------------------------------------------------

Section 4: Corrected Step And Expert Trajectory Reference

The Corrected Step represents the exact action the agent SHOULD have taken
at the failure point to remain consistent with the Optimal Trajectory.

The Expert Trajectory Reference Thought–Action pair MUST be the step in the Expert Trajectory that corresponds to, or most directly informs, the Corrected Step.

------------------------------------------------------------

STRICT OUTPUT FORMAT (NO DEVIATION)

Your output MUST strictly follow the format below.
Do NOT add, remove, or reorder sections.
If the Special Case applies, output ONLY: Object not found.

[Optimal Trajectory]
- Step 1: <description>
- Step 2: <description>
- ...

[Step-by-Step Failure Reasoning]
<Sequential comparison between the agent trajectory and the Optimal Trajectory,
ending exactly at the first detected deviation>

[Erroneous Step]
Agent Output:
Thought: <original agent thought>
Action: <original agent action>

Failure Reason:
<Why this step violates the Optimal Trajectory and what should have happened instead>

[Corrected Step]
Correct Thought: <thought aligned with the Optimal Trajectory>
Correct Action: <action aligned with the Optimal Trajectory>

[Expert Trajectory Reference]
Referenced Thought: <expert thought>
Referenced Action: <expert action>
"""

    return prompt


def parse_analysis_response(response: str) -> Tuple[List[int], List[int]]:
    """
    Parse the LLM's analysis response to extract segment indices to enhance and simplify.

    Args:
        response: The LLM's response text

    Returns:
        Tuple of (enhance_indices, simplify_indices)
    """
    enhance_indices = []
    simplify_indices = []

    # Find all [enhance] segment[i] patterns
    enhance_pattern = r'\[enhance\]\s*segment\[(\d+)\]'
    enhance_matches = re.findall(enhance_pattern, response, re.IGNORECASE)
    enhance_indices = [int(m) for m in enhance_matches]

    # Find all [simplify] segment[i] patterns
    simplify_pattern = r'\[simplify\]\s*segment\[(\d+)\]'
    simplify_matches = re.findall(simplify_pattern, response, re.IGNORECASE)
    simplify_indices = [int(m) for m in simplify_matches]

    return enhance_indices, simplify_indices


def parse_failure_analysis_response(response: str) -> Dict[str, Any]:
    """
    Parse the LLM's failure analysis response to extract key information.

    Args:
        response: The LLM's failure analysis response text

    Returns:
        Dict containing:
        - raw_response: The full raw failure analysis response text
        - erroneous_thought: The original agent thought at the error step
        - erroneous_action: The original agent action at the error step
        - failure_reason: Explanation of the failure
        - correct_thought: The corrected thought
        - correct_action: The corrected action
        - referenced_thought: The expert trajectory thought
        - referenced_action: The expert trajectory action
        - alignment_explanation: Explanation of alignment
    """
    result = {
        'raw_response': response.strip(),
        'erroneous_thought': '',
        'erroneous_action': '',
        'failure_reason': '',
        'correct_thought': '',
        'correct_action': '',
        'referenced_thought': '',
        'referenced_action': '',
        'alignment_explanation': ''
    }

    # Extract Erroneous Step
    erroneous_thought_match = re.search(r'\[Erroneous Step\].*?Thought:\s*(.+?)(?:\n|Action:)', response, re.DOTALL | re.IGNORECASE)
    if erroneous_thought_match:
        result['erroneous_thought'] = erroneous_thought_match.group(1).strip()

    erroneous_action_match = re.search(r'\[Erroneous Step\].*?Action:\s*(.+?)(?:\n\n|Failure Reason:|$)', response, re.DOTALL | re.IGNORECASE)
    if erroneous_action_match:
        result['erroneous_action'] = erroneous_action_match.group(1).strip()

    failure_reason_match = re.search(r'Failure Reason:\s*(.+?)(?:\n\n|\[Corrected Step\]|$)', response, re.DOTALL | re.IGNORECASE)
    if failure_reason_match:
        result['failure_reason'] = failure_reason_match.group(1).strip()

    # Extract Corrected Step
    correct_thought_match = re.search(r'\[Corrected Step\].*?Correct Thought:\s*(.+?)(?:\n|Correct Action:)', response, re.DOTALL | re.IGNORECASE)
    if correct_thought_match:
        result['correct_thought'] = correct_thought_match.group(1).strip()

    correct_action_match = re.search(r'Correct Action:\s*(.+?)(?:\n\n|\[Expert Trajectory Reference\]|$)', response, re.DOTALL | re.IGNORECASE)
    if correct_action_match:
        result['correct_action'] = correct_action_match.group(1).strip()

    # Extract Expert Trajectory Reference
    referenced_thought_match = re.search(r'\[Expert Trajectory Reference\].*?Referenced Thought:\s*(.+?)(?:\n|Referenced Action:)', response, re.DOTALL | re.IGNORECASE)
    if referenced_thought_match:
        result['referenced_thought'] = referenced_thought_match.group(1).strip()

    referenced_action_match = re.search(r'Referenced Action:\s*(.+?)(?:\n\n|Alignment Explanation:|$)', response, re.DOTALL | re.IGNORECASE)
    if referenced_action_match:
        result['referenced_action'] = referenced_action_match.group(1).strip()

    alignment_explanation_match = re.search(r'Alignment Explanation:\s*(.+?)(?:\n\n|$)', response, re.DOTALL | re.IGNORECASE)
    if alignment_explanation_match:
        result['alignment_explanation'] = alignment_explanation_match.group(1).strip()

    return result


def build_erroneous_step_context(conversations: List[Dict[str, str]], erroneous_step_idx: int, window: int = 3) -> str:
    """
    Build a local context window around the erroneous step from the Task Trajectory.
    Includes the previous `window` Thought/Action/Observation groups plus the Erroneous Step.

    Args:
        conversations: Full conversation list for the task
        erroneous_step_idx: Index of the erroneous step in the agent step sequence
        window: Number of steps before the erroneous step to include

    Returns:
        Formatted Erroneous Step Context text
    """
    if erroneous_step_idx < 0:
        return "[Erroneous Step Context]\nContext unavailable: erroneous step index not found."

    steps = []
    for i, conv in enumerate(conversations):
        if conv.get("from") == "gpt":
            content = conv.get("value", "")
            thought_match = re.search(r'Thought:\s*(.+?)(?:\n|Action:)', content, re.DOTALL | re.IGNORECASE)
            action_match = re.search(r'Action:\s*(.+?)(?:\n|$)', content, re.IGNORECASE)
            if thought_match and action_match:
                observation = ""
                for j in range(i + 1, len(conversations)):
                    if conversations[j].get("from") == "human":
                        observation = conversations[j].get("value", "")
                        break
                steps.append({
                    "thought": thought_match.group(1).strip(),
                    "action": action_match.group(1).strip(),
                    "observation": observation
                })

    if not steps or erroneous_step_idx >= len(steps):
        return "[Erroneous Step Context]\nContext unavailable: erroneous step index out of range."

    start_idx = max(0, erroneous_step_idx - window)
    window_count = erroneous_step_idx - start_idx

    lines = [
        "[Erroneous Step Context]",
        "From [Task Trajectory]. Context window includes up to 3 Thought/Action/Observation groups immediately before the Erroneous Step.",
        f"Context window: {window_count} step(s) before the Erroneous Step.",
        ""
    ]

    for idx in range(start_idx, erroneous_step_idx):
        step = steps[idx]
        observation = step["observation"].strip() if step["observation"] else ""
        if not observation:
            observation = "(missing)"
        lines.extend([
            f"Step {idx}:",
            f"Thought: {step['thought']}",
            f"Action: {step['action']}",
            f"Observation: {observation}",
            ""
        ])

    err_step = steps[erroneous_step_idx]
    err_observation = err_step["observation"].strip() if err_step["observation"] else ""
    if not err_observation:
        err_observation = "(missing)"
    lines.extend([
        f"Erroneous Step (step {erroneous_step_idx}):",
        f"Thought: {err_step['thought']}",
        f"Action: {err_step['action']}",
        f"Observation: {err_observation}"
    ])

    return "\n".join(lines).rstrip()


def build_modification_prompt(segments: List[str], analysis_response: str, selected_indices: List[int], task_description: str = None, enhance_indices: List[int] = None, simplify_indices: List[int] = None) -> str:
    """
    Build a legacy refiner prompt to modify specific segments (either simplify or enhance).
    Only provides the selected segments, not all segments.

    Args:
        segments: List of all segment texts
        analysis_response: The LLM's analysis response
        selected_indices: Indices of segments that were selected for modification
        task_description: Optional task description to extract from conversations
        enhance_indices: Indices of segments to enhance (for failed tasks)
        simplify_indices: Indices of segments to simplify (for successful tasks)

    Returns:
        The complete prompt for LLM
    """
    # Helper function to strip <s> and </s> tags
    def strip_tags(text: str) -> str:
        """Remove <s> and </s> tags from the beginning and end of text."""
        text = text.strip()
        if text.startswith('<s>'):
            text = text[3:].lstrip()
        if text.endswith('</s>'):
            text = text[:-4].rstrip()
        return text

    # Determine if we're enhancing or simplifying
    is_enhancing = enhance_indices and len(enhance_indices) > 0
    is_simplifying = simplify_indices and len(simplify_indices) > 0

    if is_enhancing:
        # Build enhancement prompt
        prompt = """You are a trajectory editor.
Your job is to enhance memory trajectory segments by adding emphasis and annotations
to make critical steps more prominent, while STRICTLY preserving structure and format.

==================================================
"""
    else:
        # Build simplification prompt
        prompt = """You are a trajectory editor.
You are NOT a planner.

Your job is to rewrite memory trajectory segments
using LOCAL abstractive simplification,
while STRICTLY preserving structure and format.

==================================================
"""

    # Add task description if available
    if task_description:
        prompt += f"""[Task Description]

{task_description}

==================================================
"""

    prompt += """[Selected Segments]

Only the following segments should be rewritten.
Each segment is independent.

"""

    # Add only selected segments for context
    for idx in selected_indices:
        if 0 <= idx < len(segments):
            cleaned_segment = strip_tags(segments[idx])
            prompt += f"=== Segment {idx} ===\n{cleaned_segment}\n\n"

    if is_enhancing:
        # Enhancement rules
        prompt += """==================================================
[Enhancement Rules — MUST FOLLOW EXACTLY]

For EACH segment:

--------------------------------------------------
1. Add Emphasis
--------------------------------------------------
- Add annotations like "⚠️ IMPORTANT: This step is critical for success"
- Add brief explanations of why this step is important
- Use emphasis markers to make the segment more prominent
- Keep the original structure intact

--------------------------------------------------
2. Observation
--------------------------------------------------
- If the original segment contains Observation:
  - You MUST include Observation
  - Keep it VERBATIM or add emphasis if needed
- If the original segment does NOT contain Observation:
  - You MUST NOT add Observation

--------------------------------------------------
3. Action
--------------------------------------------------
- Action MUST be copied VERBATIM
- DO NOT paraphrase
- DO NOT change arguments

--------------------------------------------------
4. Thought
--------------------------------------------------
- Keep the original thought or enhance it with explanations
- Add context about why this action is critical
- Explain potential consequences of missing this step

--------------------------------------------------
5. General Constraints
--------------------------------------------------
- Do NOT change the core meaning
- Do NOT introduce new entities
- Do NOT use information from other segments
- The enhanced segment should be longer and more detailed than the original

==================================================
[OUTPUT FORMAT — STRICT, NO DEVIATION]

For EACH segment, output EXACTLY one line:

enhanced_segment[SEGMENT_ID]: Observation: <OBSERVATION> Thought: <ENHANCED_THOUGHT> Action: <ACTION>

OR (if Observation does NOT exist)c

enhanced_segment[SEGMENT_ID]: Thought: <ENHANCED_THOUGHT> Action: <ACTION>

--------------------------------------------------
Formatting rules:
- Use square brackets [] around SEGMENT_ID
- Do NOT use quotation marks
- Do NOT add extra spaces or line breaks within the content
- Do NOT output anything else
=================================================="""
    else:
        # Simplification rules (original)
        prompt += """==================================================
[Rewrite Rules — MUST FOLLOW EXACTLY]

For EACH segment:

--------------------------------------------------
1. Observation
--------------------------------------------------
- If the original segment contains Observation:
  - You MUST include Observation
  - REMOVE all entities and details that do NOT appear in the task description and action
  - If no task-relevant entity is observed, summarize as:
    "Nothing."
  - DO NOT introduce new entities
- If the original segment does NOT contain Observation:
  - You MUST NOT add Observation

--------------------------------------------------
2. Action
--------------------------------------------------
- Action MUST be copied VERBATIM
- DO NOT paraphrase
- DO NOT change arguments
- DO NOT move Action content into Thought

--------------------------------------------------
3. Thought
--------------------------------------------------
- Prefer 2–5 word phrases
- Prefer noun phrases or short verb phrases
- Remove all descriptive, narrative, or explanatory text
- DO NOT include commands, imperatives, or new actions

--------------------------------------------------
4. General Constraints
--------------------------------------------------
- Do NOT introduce new entities
- Do NOT remove entities that appear in the original segment
- Do NOT use information from other segments
- The rewritten segment must be shorter than the original

==================================================
[OUTPUT FORMAT — STRICT, NO DEVIATION]

For EACH segment, output EXACTLY one line:

simplified_segment[SEGMENT_ID]: Observation: <COPIED_OBSERVATION> Thought: <REWRITTEN_THOUGHT> Action: <COPIED_ACTION>

OR (if Observation does NOT exist):

simplified_segment[SEGMENT_ID]: Thought: <REWRITTEN_THOUGHT> Action: <COPIED_ACTION>

--------------------------------------------------
Formatting rules:
- Use square brackets [] around SEGMENT_ID
- Do NOT use quotation marks
- Do NOT add extra spaces or line breaks
- Do NOT output anything else
=================================================="""

    return prompt


def build_failure_modification_prompt(
    segments: List[str],
    failure_analysis: Dict[str, Any],
    attention_matrix_row: List[float],
    attention_matrix_max: float,
    erroneous_step_idx: int,
    expert_segment_idx: int,
    erroneous_step_context: str,
    task_name: str = "alfworld",
) -> str:
    """
    Build the Attention-Guided Refiner prompt for failed tasks.
    This analyzes whether the LLM attended to the correct expert segment and modifies accordingly.

    Args:
        segments: List of all segment texts
        failure_analysis: Parsed failure analysis response
        attention_matrix_row: Attention scores for the erroneous step (list of scores for each segment)
        attention_matrix_max: Global maximum attention score across the full attention matrix
        erroneous_step_idx: The step index where the error occurred
        expert_segment_idx: The segment index in expert trajectory that should have been referenced
        erroneous_step_context: Formatted context window around the erroneous step
        task_name: Task/domain name for selecting prompt style

    Returns:
        The complete Attention-Guided Refiner prompt
    """
    # Helper function to strip <s> and </s> tags
    def strip_tags(text: str) -> str:
        """Remove <s> and </s> tags from the beginning and end of text."""
        text = text.strip()
        if text.startswith('<s>'):
            text = text[3:].lstrip()
        if text.endswith('</s>'):
            text = text[:-4].rstrip()
        return text

    # Build attention score section
    attention_section = "[Attention Score Distribution]\n\n"
    attention_section += f"At the erroneous step (step {erroneous_step_idx}), the LLM's attention distribution across memory segments was:\n\n"

    for i, score in enumerate(attention_matrix_row):
        attention_section += f"attention score[{i}]: {score:.4f}\n"
        attention_section += f"segment[{i}]: {strip_tags(segments[i]) if i < len(segments) else 'N/A'}\n\n"

    # Calculate statistics
    avg_score = sum(attention_matrix_row) / len(attention_matrix_row) if attention_matrix_row else 0
    expert_score = attention_matrix_row[expert_segment_idx] if expert_segment_idx < len(attention_matrix_row) else 0
    step_max_score = max(attention_matrix_row) if attention_matrix_row else 0
    step_max_score_idx = attention_matrix_row.index(step_max_score) if attention_matrix_row else -1

    # Find other high-attention segments (excluding expert segment)
    high_attention_segments = []
    avg_threshold = avg_score * 1.5
    global_threshold = attention_matrix_max * 0.5
    for i, score in enumerate(attention_matrix_row):
        if i != expert_segment_idx and score > avg_threshold and score > global_threshold:
            high_attention_segments.append((i, score))
    high_attention_segments.sort(key=lambda x: x[1], reverse=True)  # Sort by score descending

    alignment_explanation = failure_analysis.get('alignment_explanation', '').strip()
    alignment_line = f"\nAlignment Explanation: {alignment_explanation}" if alignment_explanation else ""
    llm_analysis_response = failure_analysis.get('raw_response', '').strip()
    prompt_domain = _resolve_prompt_domain(task_name)

    if prompt_domain == "sciworld":
        prompt = f"""You are given the following inputs from a failed ScienceWorld task execution:

- [Erroneous Step Context]: a trajectory excerpt containing the failure point

- [LLM Analysis Response], which includes:
  - [Erroneous Step]: the critical step that caused task failure
  - Failure Reason
  - [Corrected Step]: the step that should have been executed instead
  - [Expert Trajectory Reference] (segment[{expert_segment_idx}]): the expert segment that defines the correct behavior

- [Attention Score Distribution]: the LLM’s attention weights over Expert Trajectory segments at the moment the Erroneous Step was produced

The task is identical or highly similar to the expert trajectory. The failure point and its correct reference have already been identified.

Your task is to:

1. Analyze the attention distribution to determine which segments the LLM actually relied on when producing the erroneous Thought and Action.
2. Explain how this attention allocation led to the incorrect reasoning and behavior based on LLM Analysis Response and Erroneous Step Context.
3. Modify the relevant segment to prevent similar failures in future executions.

{erroneous_step_context}
    
=== LLM Analysis Response ===

[Erroneous Step]
Agent Output:
Thought: {failure_analysis['erroneous_thought']}
Action: {failure_analysis['erroneous_action']}

Failure Reason: {failure_analysis['failure_reason']}

[Corrected Step]
Correct Thought: {failure_analysis['correct_thought']}
Correct Action: {failure_analysis['correct_action']}

[Expert Trajectory Reference]
Referenced Thought: {failure_analysis['referenced_thought']}
Referenced Action: {failure_analysis['referenced_action']}{alignment_line}

==================================================

{attention_section}

==================================================

[Attention Analysis Guidelines]

Calculate the average attention score: {avg_score:.4f}
Expert segment[{expert_segment_idx}] received attention score: {expert_score:.4f}
Max attention score at erroneous step: {step_max_score:.4f} (at segment[{step_max_score_idx}])
Global maximum attention score in full matrix: {attention_matrix_max:.4f}
High attention definition: score > 1.5× average AND score > 0.5× global maximum
High attention thresholds: > {avg_threshold:.4f} (1.5× average) and > {global_threshold:.4f} (0.5× global maximum)

Based on the attention distribution, determine which scenario applies:

**Scenario 1: High attention to expert segment, but still failed**
- If segment[{expert_segment_idx}] has high attention ( > 1.5× average AND > 0.5× global maximum )
- AND no other segment has comparably high attention
- This suggests the LLM did reference the expert segment but it may contain errors or insufficient emphasis
- Action: Modify segment[{expert_segment_idx}] based on the Analysis Response to correct any errors and strengthen the guidance

**Scenario 2: Low attention to expert segment, no strong attention elsewhere**
- If segment[{expert_segment_idx}] does NOT satisfy the high-attention definition
- AND no other segment meets the high attention definition (all scores relatively uniform)
- This suggests the LLM failed to retrieve or recognize the expert guidance, and no strong competing signal existed.
- Action: Modify segment[{expert_segment_idx}] to make it more prominent and easier to retrieve (add emphasis, keywords, clearer structure)

**Scenario 3: Other segments have high attention (attention competition / distraction)**
- Regardless of whether segment[{expert_segment_idx}] itself has high or low attention,
- If one or more segments other than segment[{expert_segment_idx}] meet the high-attention definition ( > 1.5× average AND > 0.5× global maximum ), especially when those high-attention non-expert segments involve the same action type as the one taken in the [Erroneous Step] (e.g., both involve a take action)

- This suggests the LLM was misled by irrelevant segment[s] that competed for attention
- High-attention segments (excluding expert segment): {', '.join([f'segment[{idx}] ({score:.4f})' for idx, score in high_attention_segments[:3]]) if high_attention_segments else 'None'}
- Action: Modify BOTH the expert segment AND the misleading segmen[s]:
  - Strengthen segment[{expert_segment_idx}] to make it more relevant and prominent
  - Modify the misleading segment[s] to reduce irrelevant information or clarify their scope

[Important Notes]

- The attention score distribution may vary in complex ways beyond these three scenarios
- Use your judgment to analyze the actual attention pattern
- Focus on understanding WHY the LLM failed at the mechanism level
- Modify segments to address the root cause identified through attention analysis

==================================================

[OUTPUT FORMAT — STRICT, NO DEVIATION]

Step 1: First, provide your step-by-step analysis

[Step-by-Step Analysis]
1. Attention Pattern Analysis:
   <Analyze which scenario applies based on the attention scores>

2. Root Cause Identification:
   <Identify why the LLM made the error at the mechanism level, and determine WHICH segment(s) require modification as a direct result of this error>

3. Modification Strategy:
   <Explain HOW the identified segment(s) will be modified.
   The strategy should primarily focus on the erroneous *Thought* in the [Erroneous Step].
   It should describe how the incorrect reasoning or intention expressed
   in that Thought can be corrected, constrained, or redirected,
   with the explanation grounded in both the attention pattern analysis
   and the error analysis provided in the === LLM Analysis Response ===.>

Step 2: Then, output the modified segments

For EACH segment you modify, output the modified content in the following format:

enhanced_segment[SEGMENT_ID]: <modified segment content>

Before the "[/INST] Thought" section in enhanced_segment, you must output a text segment in the following format:
"*IMPORTANT NOTE*: I MUST <do the correct action> In this environment... If the agent performs <wrong action>, the episode immediately fails."


Example:
enhanced_segment[3]: [INST] Observation: This outside location is called the outside. Here you see: 
	the agent
	a substance called air
	a blue jay egg
	a giant tortoise egg
	a substance called wood
You also see:
	A door to the greenhouse (that is open)
	A door to the kitchen (that is open) *IMPORTANT NOTE*: I MUST enter the menu index (e.g., Action: 0) if "Ambiguous request: Please enter the number for the action you intended" appears. In this environment, if a numbered list appears, repeating the text command causes an error. If the agent performs a text repetition, the episode immediately fails. [/INST] Thought: I see several eggs outside, which are animals. I will focus on the blue jay egg. If the ambiguous prompt appears, the Action must output 0 instead of repeating the command.
Action: focus on blue jay egg

--------------------------------------------------
Formatting rules:
- Do NOT use quotation marks
- Preserve the Observation/Thought/Action structure from the original segment
- Do NOT output anything else besides the [Step-by-Step Analysis] section and enhanced_segment lines
- When writing enhanced_segment content, prefer simple, direct words and sentences.
- Use concise, command-style wording whenever possible to clearly specify the required action.
- Avoid long or complex explanations inside enhanced_segment.
==================================================
Length Constraint for each enhanced_segment::
- Apply minimal edits.
- Do not significantly increase the segment length.
- Keep enhanced_segment within 150% of the original segment length. 
- Avoid redundant explanations.
"""
        return prompt

    # Build legacy analysis prompt
    prompt = f"""{erroneous_step_context}

*Task Description*
You are given a context excerpted from a failed task execution trajectory, referred to as [Erroneous Step Context]. This trajectory corresponds to a task that is identical or highly similar to the one in the expert trajectory. The provided context includes the [Erroneous Step], representing a critical decision point within the failed execution.

A prior analysis has identified:
- The critical step that caused task failure, referred to as the [Erroneous Step].
- The step that SHOULD have been executed at that point, referred to as the [Corrected Step].
- The corresponding reference from the Expert Trajectory, referred to as the [Expert Trajectory Reference](segment[{expert_segment_idx}]), which represents the expert segment that most directly informs how the [Corrected Step] should be performed.

In addition, the [Attention Score Distribution] provides the LLM’s attention weights over different Expert Trajectory segments at the moment the [Erroneous Step] was produced.

Your task is to:
- Analyze the attention pattern to determine which Expert Trajectory segments the LLM actually relied on when producing the erroneous Thought and Action.
- Explain why this attention allocation led to the incorrect reasoning and behavior.
- Modify the relevant Expert Trajectory segment(s) to prevent similar failures in future executions.
    
=== LLM Analysis Response ===

[Erroneous Step]
Agent Output:
Thought: {failure_analysis['erroneous_thought']}
Action: {failure_analysis['erroneous_action']}

Failure Reason: {failure_analysis['failure_reason']}

[Corrected Step]
Correct Thought: {failure_analysis['correct_thought']}
Correct Action: {failure_analysis['correct_action']}

[Expert Trajectory Reference]
Referenced Thought: {failure_analysis['referenced_thought']}
Referenced Action: {failure_analysis['referenced_action']}{alignment_line}

==================================================

{attention_section}

==================================================

[Task Description]

You are given:
1. The failure analysis identifying the critical erroneous step and the expert segment that should have been referenced (segment[{expert_segment_idx}])
2. The attention score distribution at the erroneous step, showing which segments the LLM actually attended to

Your task is to analyze the attention pattern and modify the relevant segment to prevent this failure in the future.

[Attention Analysis Guidelines]

Calculate the average attention score: {avg_score:.4f}
Expert segment[{expert_segment_idx}] received attention score: {expert_score:.4f}
Max attention score at erroneous step: {step_max_score:.4f} (at segment[{step_max_score_idx}])
Global maximum attention score in full matrix: {attention_matrix_max:.4f}
High attention definition: score > 1.5× average AND score > 0.5× global maximum
High attention thresholds: > {avg_threshold:.4f} (1.5× average) and > {global_threshold:.4f} (0.5× global maximum)

Based on the attention distribution, determine which scenario applies:

**Scenario 1: High attention to expert segment, but still failed**
- If segment[{expert_segment_idx}] has high attention ( > 1.5× average AND > 0.5× global maximum )
- AND no other segment has comparably high attention
- This suggests the LLM did reference the expert segment but it may contain errors or insufficient emphasis
- Action: Modify segment[{expert_segment_idx}] based on the Analysis Response to correct any errors and strengthen the guidance

**Scenario 2: Low attention to expert segment, no strong attention elsewhere**
- If segment[{expert_segment_idx}] does NOT satisfy the high-attention definition
- AND no other segment meets the high attention definition (all scores relatively uniform)
- This suggests the LLM failed to retrieve or recognize the expert guidance, and no strong competing signal existed.
- Action: Modify segment[{expert_segment_idx}] to make it more prominent and easier to retrieve (add emphasis, keywords, clearer structure)

**Scenario 3: Other segments have high attention (attention competition / distraction)**
- Regardless of whether segment[{expert_segment_idx}] itself has high or low attention,
- If one or more segments other than segment[{expert_segment_idx}] meet the high-attention definition ( > 1.5× average AND > 0.5× global maximum ), especially when those high-attention non-expert segments involve the same action type as the one taken in the [Erroneous Step] (e.g., both involve a take action)

- This suggests the LLM was misled by irrelevant segment[s] that competed for attention
- High-attention segments (excluding expert segment): {', '.join([f'segment[{idx}] ({score:.4f})' for idx, score in high_attention_segments[:3]]) if high_attention_segments else 'None'}
- Action: Modify BOTH the expert segment AND the misleading segmen[s]:
  - Strengthen segment[{expert_segment_idx}] to make it more relevant and prominent
  - Modify the misleading segment[s] to reduce irrelevant information or clarify their scope

[Important Notes]

- The attention score distribution may vary in complex ways beyond these three scenarios
- Use your judgment to analyze the actual attention pattern
- Focus on understanding WHY the LLM failed at the mechanism level
- Modify segments to address the root cause identified through attention analysis
- If you believe a segment in the [Attention Score Distribution] contains an incorrect and entirely unnecessary action that fundamentally misdirects the agent’s behavior, such that no reasonable modification could correct the segment’s intent or outcome, you may mark this segment for deletion. Deletion should be applied with extreme caution and only when strictly necessary.

==================================================

[OUTPUT FORMAT — STRICT, NO DEVIATION]

Step 1: First, provide your step-by-step analysis

[Step-by-Step Analysis]
1. Attention Pattern Analysis:
   <Analyze which scenario applies based on the attention scores>

2. Root Cause Identification:
   <Identify why the LLM made the error at the mechanism level, and determine WHICH segment(s) require modification as a direct result of this error>

3. Modification Strategy:
   <Explain HOW the identified segment(s) will be modified.
   The strategy should primarily focus on the erroneous *Thought* in the [Erroneous Step].
   It should describe how the incorrect reasoning or intention expressed
   in that Thought can be corrected, constrained, or redirected,
   with the explanation grounded in both the attention pattern analysis
   and the error analysis provided in the === LLM Analysis Response ===.>

Step 2: Then, output the modified segments

For EACH segment you modify, output the modified content in the following format:

enhanced_segment[SEGMENT_ID]: <modified segment content>

Before the "[/INST] Thought" section in enhanced_segment, you must output a text segment in the following format:
"*IMPORTANT NOTE*: I MUST <do the correct action> In this environment... If the agent performs <wrong action>, the episode immediately fails."

If you decide a segment should be deleted due to a severe error, output:

DELETE(segment[SEGMENT_ID])

You may output DELETE(segment[SEGMENT_ID]) in addition to enhanced_segment lines in the same response,
but you MUST NOT enhance and delete the same segment.

Example:
enhanced_segment[3]: [INST] Observation: The fridge 1 is closed. *IMPORTANT NOTE*: I MUST cool the bread with the fridge directly. In this environment, the fridge can cool items without being opened. If the agent performs 'open fridge 1', the episode immediately fails. [/INST] Thought: The fridge is closed, but I do not need to open it to cool the bread. The cooling action should be performed directly on the closed fridge to be efficient.\nAction: cool bread 1 with fridge 1

enhanced_segment[9]: [INST] Observation: On the sinkbasin 1, you see a sink 1. *IMPORTANT NOTE*: I MUST clean the cloth with the sinkbasin immediately. In this environment, sinkbasins can ALWAYS be used to clean items, regardless of whether they appear empty or occupied. If the agent performs 'go to sinkbasin 2', the episode immediately fails. [/INST] Thought: I am at the sinkbasin. This is the correct location to clean the cloth. I do not need to see specific cleaning supplies or water to perform the action; the sinkbasin itself is sufficient. I will clean the cloth 1 with the sinkbasin 1 now.\nAction: clean cloth 1 with sinkbasin 1

--------------------------------------------------
Formatting rules:
- Do NOT use quotation marks
- Preserve the Observation/Thought/Action structure from the original segment
- Do NOT output anything else besides the [Step-by-Step Analysis] section, enhanced_segment lines, and DELETE lines
==================================================
Length Constraint for each enhanced_segment::
- Apply minimal edits.
- Do not significantly increase the segment length.
- Keep enhanced_segment within 125% of the original segment length. 
- Avoid redundant explanations.
"""

    return prompt


def parse_modification_response(response: str) -> Dict[int, str]:
    """
    Parse the LLM's modification response to extract modified segments.

    Args:
        response: The LLM's response text

    Returns:
        Dict mapping segment index to modified text
    """
    modifications = {}

    # More flexible pattern that handles multi-line content
    # Pattern for enhanced_segment[i]: "..." or enhanced_segment[i]: '...'
    # Using non-greedy matching and handling newlines

    # Try to find patterns with quotes
    segment_terminator = r'(?:enhanced_segment|simplified_segment|modified_segment|DELETE\s*\(|$)'
    enhanced_pattern = rf'enhanced_segment\[(\d+)\]:\s*["\'](.+?)["\'](?=\s*{segment_terminator})'
    enhanced_matches = re.findall(enhanced_pattern, response, re.DOTALL | re.IGNORECASE)
    for idx_str, content in enhanced_matches:
        modifications[int(idx_str)] = content.strip()

    simplified_pattern = rf'simplified_segment\[(\d+)\]:\s*["\'](.+?)["\'](?=\s*{segment_terminator})'
    simplified_matches = re.findall(simplified_pattern, response, re.DOTALL | re.IGNORECASE)
    for idx_str, content in simplified_matches:
        modifications[int(idx_str)] = content.strip()

    modified_pattern = rf'modified_segment\[(\d+)\]:\s*["\'](.+?)["\'](?=\s*{segment_terminator})'
    modified_matches = re.findall(modified_pattern, response, re.DOTALL | re.IGNORECASE)
    for idx_str, content in modified_matches:
        modifications[int(idx_str)] = content.strip()

    # If no matches with quotes, try without quotes (in case LLM doesn't use them)
    if not modifications:
        enhanced_pattern_no_quotes = rf'enhanced_segment\[(\d+)\]:\s*(.+?)(?=\s*{segment_terminator})'
        enhanced_matches = re.findall(enhanced_pattern_no_quotes, response, re.DOTALL | re.IGNORECASE)
        for idx_str, content in enhanced_matches:
            modifications[int(idx_str)] = content.strip()

        simplified_pattern_no_quotes = rf'simplified_segment\[(\d+)\]:\s*(.+?)(?=\s*{segment_terminator})'
        simplified_matches = re.findall(simplified_pattern_no_quotes, response, re.DOTALL | re.IGNORECASE)
        for idx_str, content in simplified_matches:
            modifications[int(idx_str)] = content.strip()

        modified_pattern_no_quotes = rf'modified_segment\[(\d+)\]:\s*(.+?)(?=\s*{segment_terminator})'
        modified_matches = re.findall(modified_pattern_no_quotes, response, re.DOTALL | re.IGNORECASE)
        for idx_str, content in modified_matches:
            modifications[int(idx_str)] = content.strip()

    return modifications


def parse_delete_segments(response: str) -> List[int]:
    """
    Parse the LLM's modification response to extract deleted segment indices.

    Args:
        response: The LLM's response text

    Returns:
        List of segment indices to delete
    """
    delete_pattern = r'DELETE\s*\(\s*segment\[(\d+)\]\s*\)'
    delete_matches = re.findall(delete_pattern, response, re.IGNORECASE)
    return [int(m) for m in delete_matches]


def find_expert_segment_index(segments: List[str], referenced_thought: str, referenced_action: str) -> int:
    """
    Find the segment index that contains both the referenced thought and action from expert trajectory.
    Uses both Thought and Action for more accurate matching to handle cases where multiple segments
    may have the same action.

    Args:
        segments: List of all segment texts
        referenced_thought: The thought from expert trajectory reference
        referenced_action: The action from expert trajectory reference

    Returns:
        The index of the segment containing both the referenced thought and action, or -1 if not found
    """
    # Normalize the referenced thought and action for comparison
    normalized_ref_thought = referenced_thought.strip().lower()
    normalized_ref_action = referenced_action.strip().lower()

    # First pass: try to find segment with both thought and action match
    # Requirement: referenced thought and action must be COMPLETELY contained in the segment
    for i, segment in enumerate(segments):
        # Extract thought and action from segment
        thought_match = re.search(r'Thought:\s*(.+?)(?:\n|Action:)', segment, re.DOTALL | re.IGNORECASE)
        action_match = re.search(r'Action:\s*(.+?)(?:\n|</s>|$)', segment, re.IGNORECASE)

        if thought_match and action_match:
            segment_thought = thought_match.group(1).strip().lower()
            segment_action = action_match.group(1).strip().lower()

            # Check if both referenced thought and action are COMPLETELY contained in segment
            # (referenced content must be substring of segment content)
            thought_match_found = normalized_ref_thought in segment_thought
            action_match_found = normalized_ref_action in segment_action

            if thought_match_found and action_match_found:
                return i

    # Second pass: if no exact match found, try action-only matching as fallback
    # (for backward compatibility)
    for i, segment in enumerate(segments):
        action_match = re.search(r'Action:\s*(.+?)(?:\n|</s>|$)', segment, re.IGNORECASE)
        if action_match:
            segment_action = action_match.group(1).strip().lower()
            # Action must be completely contained in segment
            if normalized_ref_action in segment_action:
                return i

    return -1


def apply_modifications_to_memory(
    memory_trajectory: str,
    segments: List[str],
    modifications: Dict[int, str],
    simplify_indices: List[int],
    enhance_indices: List[int] = None,
    delete_indices: List[int] = None
) -> str:
    """
    Apply the modifications to the memory trajectory.
    Replaces both simplified segments (for successful tasks) and enhanced segments (for failed tasks).
    Ensures that <s> and </s> tags are preserved when replacing segments.

    Args:
        memory_trajectory: The original memory trajectory text
        segments: The original segments (with first 3 and last 1 removed)
        modifications: Dict mapping segment index to modified text
        simplify_indices: List of segment indices that should be simplified
        enhance_indices: List of segment indices that should be enhanced (optional)
        delete_indices: List of segment indices that should be deleted (optional)

    Returns:
        The modified memory trajectory
    """
    # Helper function to check if a segment has tags
    def has_start_tag(text: str) -> bool:
        return text.strip().startswith('<s>')

    def has_end_tag(text: str) -> bool:
        return text.strip().endswith('</s>')

    def add_tags(text: str, has_start: bool, has_end: bool, original_segment: str) -> str:
        """
        Add <s>, </s>, [INST], and [/INST] tags if they were present in the original.
        Also add newline between Thought and Action.

        Format: <s>[INST] Observation: ... [/INST] Thought: ...
                Action: ... </s>
        or:     <s>Thought: ...
                Action: ... </s> (if no Observation)
        """
        result = text.strip()

        # Add newline between Thought and Action if not already present
        # Look for pattern "Thought: ... Action:" and replace with "Thought: ...\nAction:"
        if 'Action:' in result:
            # Find the position of "Action:"
            action_pos = result.find('Action:')
            if action_pos > 0:
                # Check if there's already a newline before "Action:"
                before_action = result[:action_pos]
                if not before_action.endswith('\n'):
                    # Add newline before "Action:"
                    result = before_action.rstrip() + '\n' + result[action_pos:]

        # Check if modified text already has <s> and </s> tags
        has_s_tags_in_result = result.startswith('<s>') and result.endswith('</s>')

        # Check if modified text already has [INST] and [/INST] tags
        has_inst_tags_in_result = '[INST]' in result and '[/INST]' in result

        # Check if original segment has [INST] and [/INST] (indicates Observation exists)
        has_inst_tags = '[INST]' in original_segment and '[/INST]' in original_segment

        # Only add [INST] and [/INST] if original had them AND modified text doesn't already have them
        if has_inst_tags and not has_inst_tags_in_result:
            # Segment has Observation, need to add [INST] and [/INST]
            # Expected format: "Observation: ... Thought: ...\nAction: ..."
            # Need to wrap Observation with [INST] ... [/INST]

            # Find where Observation ends (usually before "Thought:")
            if 'Thought:' in result:
                # Split at first "Thought:"
                parts = result.split('Thought:', 1)
                observation_part = parts[0].strip()
                rest_part = 'Thought:' + parts[1]

                # Wrap observation with [INST] and [/INST]
                result = f'[INST] {observation_part} [/INST] {rest_part}'
            else:
                # Fallback: just wrap the whole thing
                result = f'[INST] {result} [/INST]'

        # Only add <s> and </s> tags if original had them AND modified text doesn't already have them
        if has_start and not result.startswith('<s>'):
            result = '<s>' + result
        if has_end and not result.endswith('</s>'):
            result = result + '</s>'

        return result

    # Reconstruct the memory trajectory with modifications
    result = memory_trajectory

    # Initialize enhance_indices if not provided
    if enhance_indices is None:
        enhance_indices = []

    # Initialize delete_indices if not provided
    if delete_indices is None:
        delete_indices = []

    # First, delete requested segments
    for idx in delete_indices:
        if 0 <= idx < len(segments):
            original_segment = segments[idx]
            result = result.replace(original_segment, "", 1)

    # Apply modifications for both simplified and enhanced segments
    for idx, modified_text in modifications.items():
        if idx in delete_indices:
            continue
        # Check if this segment should be modified (either simplified or enhanced)
        if idx not in simplify_indices and idx not in enhance_indices:
            continue

        if 0 <= idx < len(segments):
            original_segment = segments[idx]

            # Check if original segment had tags
            had_start = has_start_tag(original_segment)
            had_end = has_end_tag(original_segment)

            # Add tags back to modified text if they were present
            modified_with_tags = add_tags(modified_text, had_start, had_end, original_segment)

            # Replace the original segment with the modified one
            # Use replace with count=1 to only replace the first occurrence
            result = result.replace(original_segment, modified_with_tags, 1)

    return result


def update_trajectory_file(trajectory_path: str, task_id: str, modified_memory: str):
    """
    Update the trajectory file with the modified memory.

    Args:
        trajectory_path: Path to the trajectory JSON file
        task_id: The task ID to update
        modified_memory: The modified memory trajectory text
    """
    # Load existing trajectories
    trajectories = []
    try:
        with open(trajectory_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if content:  # Only parse if file is not empty
                trajectories = json.loads(content)
    except FileNotFoundError:
        # File doesn't exist yet, will create it
        trajectories = []
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse trajectory file, starting fresh: {e}")
        trajectories = []

    # Find and update the trajectory for this task
    updated_entry = {
        "task_id": task_id,
        "modified_memory": modified_memory,
        "timestamp": str(json.dumps({"updated": True}))
    }

    # Check if task already exists
    found = False
    for i, traj in enumerate(trajectories):
        if traj.get("task_id") == task_id:
            trajectories[i] = updated_entry
            found = True
            break

    if not found:
        trajectories.append(updated_entry)

    # Save back to file
    with open(trajectory_path, 'w', encoding='utf-8') as f:
        json.dump(trajectories, f, indent=2, ensure_ascii=False)


def update_original_memory_file(
    memory_path: str,
    task_description: str,
    modified_memory: str,
    memory_task_name: Optional[str] = None,
):
    """
    Update the original memory file (e.g., allright4trial.json) with the modified trajectory.

    Matching strategy:
    - Prefer `memory_task_name` (typically `state.memory_matched_task`) to locate the entry by `task_name`.
    - Fall back to `task_description` when `memory_task_name` is unavailable.

    Replacement strategy:
    - For ALFWorld-style entries (containing "You are in the middle of a room."), replace the substring
      from that marker to the last </s> tag.
    - For SciWorld-style entries, replace from the first occurrence of "Your task is to" to the last </s> tag.

    Args:
        memory_path: Path to the original memory file (e.g., ./data/allright4trial.json)
        task_description: Task description extracted from the prompt (may be empty for some domains)
        modified_memory: The modified memory trajectory text (starting from \"Your task is to ...\")
        memory_task_name: Optional canonical task name from memory matching (e.g., `state.memory_matched_task`)
    Returns:
        True if the memory file was updated and saved successfully, otherwise False.
    """
    try:
        with open(memory_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Warning: Memory file not found: {memory_path}")
        return False
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse memory file: {e}")
        return False

    # Normalize task description / task name for matching (lowercase, strip punctuation)
    def normalize_task(task: str) -> str:
        return task.lower().strip().rstrip('.')

    normalized_from_description = normalize_task(task_description) if task_description else ""
    normalized_from_memory = normalize_task(memory_task_name) if memory_task_name else ""

    # Build candidate match keys in priority order:
    # 1) memory_task_name (i.e., state.memory_matched_task), if provided
    # 2) task_description extracted from the prompt, as a fallback
    match_candidates: List[Tuple[str, str]] = []
    if normalized_from_memory:
        match_candidates.append(("memory_task_name", normalized_from_memory))
    if normalized_from_description:
        match_candidates.append(("task_description", normalized_from_description))

    if not match_candidates:
        print("Warning: update_original_memory_file called without any valid match key")
        return False

    # Find the matching entry by task_name
    found = False
    matched_label = ""
    for entry in data:
        task_name = entry.get('task_name', '')
        normalized_task_name = normalize_task(task_name)

        for label, target in match_candidates:
            if target and normalized_task_name == target:
                matched_label = label
                found = True
                break

        if not found:
            continue

        # Get the trajectory field
        if 'trajectory' not in entry:
            print(f"Warning: No trajectory found for task '{task_name}'")
            found = False
            continue

        original_trajectory = entry['trajectory']

        # Locate the segment of trajectory that should be replaced.
        # For ALFWorld-style trajectories, we use the room marker.
        # For SciWorld-style trajectories, we fall back to the task marker.
        room_marker = "You are in the middle of a room."
        room_idx = original_trajectory.find(room_marker)

        if room_idx != -1:
            # ALFWorld: replace from first room observation to last </s>
            prefix = original_trajectory[:room_idx]
        else:
            # SciWorld (and other ScienceWorld-style prompts):
            # 'trajectory' starts with [INST] instructions, then another [INST] block:
            #   [INST] Your task is to ...
            # We preserve everything before the first occurrence of "Your task is to".
            task_marker = "Your task is to"
            task_idx = original_trajectory.find(task_marker)
            if task_idx == -1:
                print(
                    f"Warning: Could not find room or task marker in task '{task_name}'"
                )
                found = False
                continue
            prefix = original_trajectory[:task_idx]

        # Find the last </s> in modified_memory
        last_end_tag_idx = modified_memory.rfind('</s>')

        if last_end_tag_idx == -1:
            print(f"Warning: No </s> tag found in modified memory for task '{task_name}'")
            found = False
            continue

        # Extract the part to replace (including </s>)
        modified_trajectory_part = modified_memory[: last_end_tag_idx + 4]  # +4 to include </s>

        # Keep everything after the last </s> in the original
        original_last_end_tag = original_trajectory.rfind('</s>')
        if original_last_end_tag != -1:
            suffix = original_trajectory[original_last_end_tag + 4 :]  # +4 to skip </s>
        else:
            suffix = ""

        # Reconstruct the trajectory
        new_trajectory = prefix + modified_trajectory_part + suffix

        # Update the trajectory
        entry['trajectory'] = new_trajectory

        print(
            f"✓ Updated task '{task_name}' in memory file "
            f"(matched by {matched_label or 'unknown_key'})"
        )
        break

    if not found:
        # Prefer detailed warning if we had both keys
        if normalized_from_memory and normalized_from_description:
            print(
                f"Warning: Task not found in memory file. "
                f"memory_task_name='{memory_task_name}', task_description='{task_description}'"
            )
        elif normalized_from_memory:
            print(f"Warning: Task '{memory_task_name}' not found in memory file")
        else:
            print(f"Warning: Task '{task_description}' not found in memory file")
        print(f"Available tasks: {[entry.get('task_name', '') for entry in data[:5]]}...")
        return False

    # Save back to file
    try:
        with open(memory_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✓ Successfully saved updated memory file: {memory_path}")
        return True
    except Exception as e:
        print(f"Error: Failed to save memory file: {e}")
        return False


def save_memory_update_conversation(
    output_path: str,
    task_id: str,
    analysis_prompt: str,
    analysis_response: str,
    modification_prompt: str,
    modification_response: str,
    success: bool
):
    """
    Save the memory update conversation to a TXT file.

    Args:
        output_path: Path to save the conversation TXT file (e.g., outputs_path/model_name/task_name/conv/task_id.txt)
        task_id: The task ID
        analysis_prompt: The Semantic Reflector prompt sent to LLM
        analysis_response: The LLM's Semantic Reflector response
        modification_prompt: The Attention-Guided Refiner prompt sent to LLM
        modification_response: The LLM's Attention-Guided Refiner response
        success: Whether the task was successful
    """
    from pathlib import Path

    # Create parent directory if needed
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Format the conversation as text
    conversation_text = f"""Task ID: {task_id}
Success: {success}

{'='*80}
STAGE 1: SEMANTIC REFLECTOR
{'='*80}

[Semantic Reflector Prompt]
{analysis_prompt}

{'='*80}

[Semantic Reflector Response]
{analysis_response}

{'='*80}
STAGE 2: ATTENTION-GUIDED REFINER
{'='*80}

[Attention-Guided Refiner Prompt]
{modification_prompt}

{'='*80}

[Attention-Guided Refiner Response]
{modification_response}

{'='*80}
"""

    # Save to TXT file
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(conversation_text)
        print(f"✓ Saved memory update conversation to: {output_path}")
    except Exception as e:
        print(f"Error: Failed to save conversation file: {e}")
