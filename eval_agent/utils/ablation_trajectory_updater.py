"""
Ablation trajectory updater prompts.

This module keeps the same parsing and memory-editing helpers as
trajectory_updater.py, but changes the update prompts so a single LLM call
per branch directly emits memory edits. No attention scores are shown or used.
"""
from typing import List

from eval_agent.utils.trajectory_updater import *  # noqa: F401,F403
from eval_agent.utils.trajectory_updater import _resolve_prompt_domain


def _strip_tags(text: str) -> str:
    text = text.strip()
    if text.startswith("<s>"):
        text = text[3:].lstrip()
    if text.endswith("</s>"):
        text = text[:-4].rstrip()
    return text


def _format_indexed_segments(segments: List[str]) -> str:
    segment_text = "[Successful Memory Trajectory Segments]\n"
    segment_text += "Reminder: segment indices start from 0, not 1.\n\n"
    for idx, segment in enumerate(segments):
        segment_text += f"=== Segment {idx} ===\n"
        segment_text += f"segment[{idx}]: {_strip_tags(segment)}\n\n"
    return segment_text


def build_success_analysis_prompt(
    agent_trajectory: str,
    expert_trajectory_segments: List[str],
    task_name: str = "alfworld",
) -> str:
    """
    Build a one-stage success-branch ablation prompt.

    The model performs redundancy analysis and directly outputs memory edits
    instead of returning indices for a second attention-aware modification pass.
    """
    prompt_domain = _resolve_prompt_domain(task_name)
    expert_segments_text = _format_indexed_segments(expert_trajectory_segments)

    if prompt_domain == "webshop":
        domain_guidance = """WebShop-specific criteria:
- Prefer simplifying observation-heavy search or product pages when most products, reviews, metadata, or options do not affect the chosen action.
- Keep product evidence needed to justify the unchanged action.
- Do not remove a required option selection or the decisive evidence for the purchased item.
- Keep Action content exactly unchanged for every simplified or modified segment."""
    elif prompt_domain == "sciworld":
        domain_guidance = """ScienceWorld-specific criteria:
- Prefer simplifying observations with many irrelevant objects or repeated room descriptions.
- Keep details required for the next scientific operation, measurement, classification, or placement.
- Do not delete a segment that performs a required state-changing action.
- Keep Action content exactly unchanged for every simplified or modified segment."""
    else:
        domain_guidance = """ALFWorld-specific criteria:
- Prefer simplifying repeated navigation, redundant observations, or low-value search details.
- Do not delete or weaken segments that locate, take, clean, heat, cool, place, or otherwise transform a task-critical object.
- If deleting a segment makes the next segment inconsistent, output a minimal modified_segment for the next segment.
- Keep Action content exactly unchanged for every simplified or modified segment."""

    return f"""{agent_trajectory}

{expert_segments_text}

[Ablation Success Update Task]

The task execution was successful. You must perform the redundancy analysis and the memory edit in this single response.
Do not use attention scores. Do not mention attention.

Goal:
Simplify or delete only memory segments that are redundant for future in-context learning, while preserving task correctness.

Global constraints:
- Segment[0] MUST NEVER be simplified or deleted.
- It is valid that no segment should be changed.
- Prefer DELETE when the segment has no meaningful instructional value. Prefer SIMPLIFY when the segment has at least some instructional value.
- When simplifying, preserve the Observation/Thought/Action structure when present.
- Copy every Action verbatim. Do not paraphrase, reorder, or invent actions.
- Do not add new entities, locations, products, scientific facts, or external information.

{domain_guidance}

[Required Reasoning]
Briefly identify the redundant segment candidates and justify the final operation for each selected segment.

[OUTPUT FORMAT - STRICT]

First output:
[Analysis]
<concise redundancy analysis>

Then output zero or more operations using ONLY these formats:

simplified_segment[SEGMENT_ID]: <full simplified segment content>
DELETE(segment[SEGMENT_ID])
modified_segment[SEGMENT_ID]: <full corrected segment content after a deletion; Action must be unchanged>

If no operation should be performed, output exactly this single line after [Analysis]:
No segment that needs to be simplified

Formatting rules:
- Do NOT use quotation marks around segment content.
- Do NOT output attention scores or attention-based reasoning.
- Do NOT output any operation for segment[0].
"""


def build_failure_analysis_prompt(
    agent_trajectory: str,
    expert_trajectory: str,
    expert_trajectory_segments: List[str] = None,
    task_name: str = "alfworld",
) -> str:
    """
    Build a one-stage failure-branch ablation prompt.

    The model diagnoses the first failure and directly emits enhanced memory
    segments, without an attention-aware modification prompt.
    """
    prompt_domain = _resolve_prompt_domain(task_name)
    segments = expert_trajectory_segments or []
    indexed_segments = _format_indexed_segments(segments) if segments else ""

    if prompt_domain == "webshop":
        domain_guidance = """WebShop-specific failure guidance:
- Check product type, quantity, size, weight, color, style, price, and required option clicks.
- Common errors include missing attribute clicks, buying a partially matching product, hallucinating a click target, stopping search too early, or clicking Buy Now too soon.
- Enhance the expert segment that most directly teaches the corrected shopping decision."""
    elif prompt_domain == "sciworld":
        domain_guidance = """ScienceWorld-specific failure guidance:
- Build the corrected step from the expert trajectory only.
- Check scientific task order, object focus, measurement, connection, classification, and required final placement.
- Enhance the expert segment that most directly teaches the missing or corrected operation."""
    else:
        domain_guidance = """ALFWorld-specific failure guidance:
- Build the corrected step from the expert trajectory, abstracting away environment-specific object locations.
- Respect required object state changes and ordering, such as locate, take, clean, heat, cool, and place.
- Enhance the expert segment that most directly teaches the corrected step."""

    return f"""{agent_trajectory}

[Successful Memory Trajectory (Expert Trajectory)]
{expert_trajectory}

{indexed_segments}

[Ablation Failure Update Task]

The task execution failed. You must perform the failure analysis and the memory edit in this single response.
Do not use attention scores. Do not mention attention.

Your objectives:
1. Construct the minimal correct trajectory implied by the successful memory trajectory.
2. Identify the FIRST erroneous Thought/Action in the agent trajectory.
3. State the corrected Thought/Action.
4. Select the indexed memory segment(s) that most directly teach the corrected behavior.
5. Directly output enhanced_segment[...] edits for those selected segment(s).

{domain_guidance}

Special case:
If the agent only searched for the target object/product and it was never found, output exactly:
[Object not found]

Edit constraints:
- Usually enhance exactly one segment: the expert segment that best supports the corrected step.
- Enhance more than one segment only when multiple expert segments are semantically required for the correction.
- Do not use attention, retrieval, or saliency as a reason for selecting segments.
- Preserve the original Observation/Thought/Action structure.
- Copy every Action verbatim from the original memory segment.
- Do not invent new entities, locations, products, or scientific facts.
- Add only concise guidance that would prevent the diagnosed failure in future similar tasks.
- DELETE(segment[...]) is allowed only if a memory segment is semantically wrong or actively harmful, not merely verbose.

[OUTPUT FORMAT - STRICT]

[Failure Analysis]
Optimal Trajectory:
- Step 1: <description>
- Step 2: <description>
- ...

First Erroneous Step:
Thought: <original agent thought>
Action: <original agent action>

Failure Reason:
<why this is the first error>

Corrected Step:
Correct Thought: <correct thought>
Correct Action: <correct action>

Selected Memory Segment(s):
segment[<i>]: <why this segment should be edited>

[Memory Edits]
For each edited segment, output ONLY one of:

enhanced_segment[SEGMENT_ID]: <full enhanced segment content>
DELETE(segment[SEGMENT_ID])

Formatting rules:
- Do NOT use quotation marks around segment content.
- Do NOT output simplified_segment in the failure branch.
- Do NOT output attention scores or attention-based reasoning.
"""
