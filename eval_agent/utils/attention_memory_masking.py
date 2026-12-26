import json
from typing import Any, Dict, List, Tuple

from eval_agent.utils.memory import find_trajectory_by_task_name, load_trajectory_data
from eval_agent.utils.prompt_segmentation import segment_prompt

TOP_ATTENTION_RATIO = 0.20


def _get_first_human_turn(conversations: List[Dict[str, Any]]) -> str:
    for turn in conversations:
        if turn.get("from") == "human":
            value = turn.get("value", "")
            if isinstance(value, str) and value:
                return value
    raise ValueError("No non-empty human turn found in attention source JSON")


def _compute_segment_step_max_scores(normed_attention_matrix: List[List[float]]) -> List[float]:
    if not normed_attention_matrix:
        raise ValueError("normed_attention_matrix is empty")

    num_cols = len(normed_attention_matrix[0])
    if num_cols == 0:
        raise ValueError("normed_attention_matrix has zero columns")

    segment_max_scores = [float("-inf")] * num_cols
    for row_idx, row in enumerate(normed_attention_matrix):
        if len(row) != num_cols:
            raise ValueError(
                f"Inconsistent normed_attention_matrix row length at row {row_idx}: "
                f"expected {num_cols}, got {len(row)}"
            )
        for col_idx, score in enumerate(row):
            score_val = float(score)
            if score_val > segment_max_scores[col_idx]:
                segment_max_scores[col_idx] = score_val

    # Defensive fallback for cases with no valid rows (shouldn't happen after checks).
    return [0.0 if v == float("-inf") else v for v in segment_max_scores]


def _build_memory_segments_for_alignment(
    memory_trajectory: str,
    task_name: str = "alfworld",
) -> List[str]:
    synthetic_prompt = (
        "[INST] placeholder [/INST] "
        "Here is a relevant example from memory that may help you solve similar tasks:"
        + memory_trajectory
        + "\n\n---\n\nNow, here is the task.\nDUMMY"
    )
    segments = segment_prompt(synthetic_prompt, task_name=task_name)

    if len(segments) < 5:
        raise ValueError(
            f"Unexpected segmentation result for memory trajectory: {len(segments)} segments"
        )

    # Keep only memory interaction segments; remove first 3 and last 1 to align with normed_attention_matrix.
    return segments[3:-1]


def _replace_first_occurrence(text: str, target: str, replacement: str) -> Tuple[str, bool]:
    idx = text.find(target)
    if idx == -1:
        return text, False

    new_text = text[:idx] + replacement + text[idx + len(target):]
    return new_text, True


def _select_top_attention_indices(
    segment_scores: List[float],
    ratio: float = TOP_ATTENTION_RATIO,
) -> List[int]:
    if not segment_scores:
        return []

    num_segments = len(segment_scores)
    # Strict round-half-up on ratio * num_segments, with no lower bound.
    # Example: 12 * 0.2 = 2.4 -> 2.
    num_to_mask = int(num_segments * ratio + 0.5)
    num_to_mask = min(num_segments, num_to_mask)

    ranked_indices = sorted(
        range(num_segments),
        key=lambda i: segment_scores[i],
        reverse=True,
    )
    return ranked_indices[:num_to_mask]


def build_masked_memory_override_from_attention(
    attention_json_path: str,
    memory_path: str,
    task_name: str = "alfworld",
) -> Dict[str, Any]:
    """
    Build one runtime memory override using an attention trace.

    Workflow:
    1) Read first human prompt from `attention_json_path`.
    2) Segment with `segment_prompt(..., task_name=task_name)`.
    3) Remove first 3 and last 1 segment to align with normed_attention_matrix.
    4) Compute each segment's max attention over steps from normed_attention_matrix.
    5) Mask the top-20% segments by this score in matched memory trajectory with '<masked>'.
    """
    with open(attention_json_path, "r", encoding="utf-8") as f:
        attention_data = json.load(f)

    meta = attention_data.get("meta", {})
    conversations = attention_data.get("conversations", [])
    if not isinstance(conversations, list):
        raise ValueError("Invalid attention JSON: 'conversations' must be a list")

    normed_attention_matrix = meta.get("normed_attention_matrix")
    if not isinstance(normed_attention_matrix, list):
        raise ValueError("Invalid attention JSON: missing 'meta.normed_attention_matrix'")

    first_human_prompt = _get_first_human_turn(conversations)
    prompt_segments = segment_prompt(first_human_prompt, task_name=task_name)
    aligned_prompt_segments = prompt_segments[3:-1]

    segment_scores = _compute_segment_step_max_scores(normed_attention_matrix)
    if len(aligned_prompt_segments) != len(segment_scores):
        raise ValueError(
            "Segment alignment mismatch: "
            f"prompt segments after trim = {len(aligned_prompt_segments)}, "
            f"normed_attention_matrix columns = {len(segment_scores)}"
        )

    target_segment_indices = _select_top_attention_indices(segment_scores)

    memory_matched_task = meta.get("memory_matched_task")
    if not memory_matched_task:
        raise ValueError("Invalid attention JSON: missing 'meta.memory_matched_task'")

    memory_data = load_trajectory_data(memory_path)
    matched_trajectory, matched_task = find_trajectory_by_task_name(memory_matched_task, memory_data)
    if not matched_trajectory:
        raise ValueError(
            "Could not find matched memory trajectory in memory file for task: "
            f"{memory_matched_task}"
        )

    memory_segments = _build_memory_segments_for_alignment(
        matched_trajectory,
        task_name=task_name,
    )
    for segment_idx in target_segment_indices:
        if segment_idx >= len(memory_segments):
            raise ValueError(
                f"Mask index out of range: {segment_idx} >= {len(memory_segments)}"
            )

    masked_trajectory = matched_trajectory
    for segment_idx in sorted(target_segment_indices):
        target_segment = memory_segments[segment_idx]
        masked_trajectory, replaced = _replace_first_occurrence(
            masked_trajectory,
            target_segment,
            "<masked>",
        )

        if not replaced:
            stripped = target_segment.strip()
            if stripped:
                masked_trajectory, replaced = _replace_first_occurrence(
                    masked_trajectory,
                    stripped,
                    "<masked>",
                )

        if not replaced:
            raise ValueError(
                "Failed to replace target segment in matched memory trajectory. "
                f"segment_idx={segment_idx}"
            )

    target_segment_scores = [segment_scores[i] for i in target_segment_indices]
    primary_idx = target_segment_indices[0] if target_segment_indices else None
    primary_score = target_segment_scores[0] if target_segment_scores else 0.0
    return {
        "memory_matched_task": matched_task or memory_matched_task,
        "memory_similarity": meta.get("memory_similarity"),
        "memory_match_method": "attention_mask_top20pct_stepmax",
        # Keep singular fields for backward compatibility.
        "masked_segment_index": primary_idx,
        "masked_segment_attention_sum": primary_score,
        "masked_segment_attention_score": primary_score,
        "masked_segment_indices": target_segment_indices,
        "masked_segment_attention_sums": target_segment_scores,
        "masked_segment_attention_scores": target_segment_scores,
        "masked_segment_count": len(target_segment_indices),
        "trajectory": masked_trajectory,
    }
