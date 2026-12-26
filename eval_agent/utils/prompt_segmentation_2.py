import re
from typing import List, Tuple


MEMORY_INTRO = "Here is a relevant example from memory that may help you solve similar tasks:"
FINAL_S_MARK = "<s>\n\n---"


def segment_prompt(prompt: str) -> List[str]:
    """
    Lossless segmentation:
    - ''.join(segments) == prompt
    - '---' is NOT a standalone segment
    - the last <s> and everything after it is ONE segment
    """

    segments = []

    # ------------------------------------------------------------
    # 1. system + instruction + memory intro
    # ------------------------------------------------------------
    idx_intro = prompt.find(MEMORY_INTRO)
    if idx_intro == -1:
        return [prompt]

    intro_end = idx_intro + len(MEMORY_INTRO)
    segments.append(prompt[:intro_end])

    rest = prompt[intro_end:]

    # ------------------------------------------------------------
    # 2. 找到最后一个 <s>\n\n--- （关键！）
    # ------------------------------------------------------------
    idx_final_s = rest.find(FINAL_S_MARK)
    if idx_final_s == -1:
        # 没有 current task，整段当 memory
        segments.extend(_split_memory_interactions(rest))
        return segments

    memory_part = rest[:idx_final_s]
    tail_part = rest[idx_final_s:]  # 👈 最后一个 segment，整体保留

    # ------------------------------------------------------------
    # 3. 切 memory（只切 interaction，不碰 tail）
    # ------------------------------------------------------------
    segments.extend(_split_memory_interactions(memory_part))

    # ------------------------------------------------------------
    # 4. 最后一个 segment：<s> + --- + current task + chatml
    # ------------------------------------------------------------
    segments.append(tail_part)

    return segments


# ============================================================
# Memory interaction 切分（无损）
# ============================================================
def _split_memory_interactions(text: str) -> List[str]:
    """
    Split memory example into:
    - env description
    - task
    - alternating Thought/Action and Observation
    LOSSLESS slicing
    """

    segments = []
    cursor = 0

    # 1️⃣ 环境描述
    env_match = re.search(
        r"You are in the middle of a room\..*?\n\n",
        text,
        re.DOTALL
    )
    if env_match:
        segments.append(text[:env_match.end()])
        cursor = env_match.end()

    # 2️⃣ task
    task_match = re.search(
        r"Your task is to:.*?\[/INST\]",
        text[cursor:],
        re.DOTALL
    )
    if task_match:
        end = cursor + task_match.end()
        segments.append(text[cursor:end])
        cursor = end

    # 3️⃣ interaction blocks
    interaction_pattern = re.compile(
        r"""
        (?:
            Thought:.*?Action:.*?</s>      # Thought + Action
          |
            <s>\[INST\]\s*Observation:.*?\[/INST\]  # Observation
        )
        """,
        re.DOTALL | re.VERBOSE
    )

    for m in interaction_pattern.finditer(text, cursor):
        start, end = m.span()

        gap = text[cursor:start]

        if gap.strip():
            # 非纯空白，作为独立 segment
            segments.append(gap)
            segments.append(text[start:end])
        else:
            # 纯空白，归属到当前 interaction
            segments.append(gap + text[start:end])

        cursor = end

    if cursor < len(text):
        segments.append(text[cursor:])

    return segments


def get_segment_token_ranges(prompt: str, segments: List[str], tokenizer) -> List[Tuple[int, int]]:
    """
    Get the token ranges for each segment in the prompt.
    Ensures no overlap and no gaps - each token belongs to exactly one segment.

    Args:
        prompt: The full prompt string
        segments: List of semantic segments (must satisfy ''.join(segments) == prompt)
        tokenizer: The tokenizer to use

    Returns:
        List of (start_token_idx, end_token_idx) tuples for each segment
    """
    # Verify lossless segmentation
    reconstructed = ''.join(segments)
    if reconstructed != prompt:
        raise ValueError(f"Segments do not reconstruct the original prompt. "
                        f"Expected length {len(prompt)}, got {len(reconstructed)}")

    # Tokenize the full prompt
    full_tokens = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = full_tokens['input_ids']
    offset_mapping = full_tokens.get('offset_mapping', None)

    # If no offset_mapping, fall back to simple token counting
    if offset_mapping is None:
        # Approximate: tokenize each segment and accumulate token counts
        segment_ranges = []
        token_start = 0
        for segment in segments:
            seg_tokens = tokenizer(segment, add_special_tokens=False)['input_ids']
            token_end = token_start + len(seg_tokens)
            segment_ranges.append((token_start, token_end))
            token_start = token_end
        return segment_ranges

    # Find character positions of each segment in the prompt
    segment_ranges = []
    char_pos = 0
    prev_token_end = 0  # Track the last token index to avoid overlap

    for segment in segments:
        char_start = char_pos
        char_end = char_start + len(segment)

        # Find corresponding token range
        token_start = None
        token_end = None

        for i, (offset_start, offset_end) in enumerate(offset_mapping):
            # Skip tokens already assigned to previous segments
            if i < prev_token_end:
                continue

            # Find first token that overlaps with segment start
            if token_start is None and offset_end > char_start:
                token_start = i

            # Find last token that overlaps with segment
            # A token belongs to this segment if its START is before segment end
            if token_start is not None and offset_start < char_end:
                token_end = i + 1
            elif token_start is not None:
                # We've passed the segment boundary
                break

        # Handle edge cases
        if token_start is None:
            token_start = prev_token_end
        if token_end is None:
            token_end = token_start

        # Ensure no overlap with previous segment
        token_start = max(token_start, prev_token_end)
        token_end = max(token_end, token_start)

        segment_ranges.append((token_start, token_end))
        prev_token_end = token_end
        char_pos = char_end

    # Verify coverage: last segment should end at total token count
    total_tokens = len(input_ids)
    if prev_token_end < total_tokens:
        # Extend the last segment to cover remaining tokens
        if segment_ranges:
            last_start, _ = segment_ranges[-1]
            segment_ranges[-1] = (last_start, total_tokens)

    return segment_ranges
