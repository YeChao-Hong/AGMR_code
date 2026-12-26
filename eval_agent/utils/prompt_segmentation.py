import re
from typing import List, Tuple


MEMORY_INTRO = "Here is a relevant example from memory that may help you solve similar tasks:"
FINAL_S_MARK = "<s>\n\n---"
WEBSHOP_FINAL_TASK_MARK = "<s>\n\n---\n\nNow, here is the task.\n"
WEBSHOP_FINAL_TASK_MARK_FALLBACK = "\n\n---\n\nNow, here is the task.\n"


def segment_prompt(prompt: str, task_name: str = "alfworld") -> List[str]:
    """
    Lossless prompt segmentation with task-specific strategies.

    - ''.join(segments) == prompt
    - '---' is NOT a standalone segment
    - the last <s> and everything after it is ONE segment

    Args:
        prompt: Full model prompt.
        task_name: Task/domain name, e.g. "alfworld", "sciworld", "webshop".
            Unknown task names fall back to the alfworld strategy.
    """
    normalized_task = (task_name or "alfworld").strip().lower()

    if normalized_task == "sciworld":
        return _segment_prompt_sciworld(prompt)
    if normalized_task == "webshop":
        return _segment_prompt_webshop(prompt)
    return _segment_prompt_alfworld(prompt)


def _segment_prompt_alfworld(prompt: str) -> List[str]:
    """
    ALFWorld segmentation strategy.
    MEMORY_INTRO is grouped with all text before it into the same segment.
    """
    segments = []

    # 1. system + instruction + memory intro (same segment)
    idx_intro = prompt.find(MEMORY_INTRO)
    if idx_intro == -1:
        return [prompt]

    intro_end = idx_intro + len(MEMORY_INTRO)
    segments.append(prompt[:intro_end])

    rest = prompt[intro_end:]

    # 2. find last <s>\n\n---
    idx_final_s = rest.find(FINAL_S_MARK)
    if idx_final_s == -1:
        # no current task marker, treat all as memory
        segments.extend(_split_memory_interactions(rest))
        return segments

    memory_part = rest[:idx_final_s]
    tail_part = rest[idx_final_s:]  # keep as the final segment

    # 3. split memory interactions only
    segments.extend(_split_memory_interactions(memory_part))

    # 4. final segment: <s> + --- + current task + chatml
    segments.append(tail_part)

    return segments


def _segment_prompt_sciworld(prompt: str) -> List[str]:
    """
    SciWorld segmentation strategy.
    MEMORY_INTRO is its own standalone segment.
    """
    segments = []

    # 1. text before MEMORY_INTRO
    idx_intro = prompt.find(MEMORY_INTRO)
    if idx_intro == -1:
        return [prompt]

    intro_end = idx_intro + len(MEMORY_INTRO)
    segments.append(prompt[:idx_intro])
    segments.append(prompt[idx_intro:intro_end])

    rest = prompt[intro_end:]

    # 2. find last <s>\n\n---
    idx_final_s = rest.find(FINAL_S_MARK)
    if idx_final_s == -1:
        # no current task marker, treat all as memory
        segments.extend(_split_memory_interactions(rest))
        return segments

    memory_part = rest[:idx_final_s]
    tail_part = rest[idx_final_s:]  # keep as the final segment

    # 3. split memory interactions only
    segments.extend(_split_memory_interactions(memory_part))

    # 4. final segment: <s> + --- + current task + chatml
    segments.append(tail_part)

    return segments


def _segment_prompt_webshop(prompt: str) -> List[str]:
    """
    WebShop segmentation strategy for the standard memory-augmented prompt.

    Segment layout before the first memory Thought/Action:
    0. text before MEMORY_INTRO
    1. MEMORY_INTRO itself
    2. the first memory task block up to `[/INST]`
    """
    segments = []

    idx_intro = prompt.find(MEMORY_INTRO)
    if idx_intro == -1:
        return [prompt]

    intro_end = idx_intro + len(MEMORY_INTRO)
    segments.append(prompt[:idx_intro])
    segments.append(prompt[idx_intro:intro_end])

    rest = prompt[intro_end:]
    idx_final_s = rest.find(WEBSHOP_FINAL_TASK_MARK)

    if idx_final_s == -1:
        idx_final_s = rest.find(WEBSHOP_FINAL_TASK_MARK_FALLBACK)
        if idx_final_s != -1 and rest[:idx_final_s].endswith("<s>"):
            idx_final_s -= len("<s>")

    if idx_final_s == -1:
        memory_part = rest
        tail_part = ""
    else:
        memory_part = rest[:idx_final_s]
        tail_part = rest[idx_final_s:]

    segments.extend(_split_webshop_memory_interactions(memory_part))

    if tail_part:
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
    # 3️⃣ interaction blocks（Observation + Thought/Action 合并）
    interaction_pattern = re.compile(
        r"""
        # Observation + Thought/Action (preferred)
        (
            <s>\[INST\]\s*Observation:.*?\[/INST\]      # Observation
            \s*                                       # whitespace
            Thought:.*?Action:.*?</s>                 # Thought + Action
        )
        |
        # Fallback: Observation only
        (
            <s>\[INST\]\s*Observation:.*?\[/INST\]
        )
        |
        # Fallback: Thought + Action only
        (
            Thought:.*?Action:.*?</s>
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


def _split_webshop_memory_interactions(text: str) -> List[str]:
    """
    Split WebShop memory examples into:
    - first memory task block
    - interaction blocks

    LOSSLESS slicing.
    """
    segments = []
    cursor = 0

    first_inst_end = text.find("[/INST]", cursor)
    if first_inst_end != -1:
        first_inst_end += len("[/INST]")
        segments.append(text[:first_inst_end])
        cursor = first_inst_end

    segments.extend(_split_webshop_interactions(text[cursor:]))
    return segments


def _split_webshop_interactions(text: str) -> List[str]:
    """
    Split WebShop memory interactions, preserving all whitespace.
    """
    segments = []
    cursor = 0

    interaction_pattern = re.compile(
        r"""
        (
            <s>\[INST\].*?\[/INST\]
            \s*
            Thought:.*?Action:.*?</s>
        )
        |
        (
            Thought:.*?Action:.*?</s>
        )
        |
        (
            <s>\[INST\].*?\[/INST\]
        )
        """,
        re.DOTALL | re.VERBOSE
    )

    for m in interaction_pattern.finditer(text):
        start, end = m.span()
        gap = text[cursor:start]

        if gap.strip():
            segments.append(gap)
            segments.append(text[start:end])
        else:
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
