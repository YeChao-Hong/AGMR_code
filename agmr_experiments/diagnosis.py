"""Section 2.4. Reconstruct failed decisions from saved ALFWorld Reflector logs."""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Dict, Sequence

from fastchat.conversation import get_conv_template
from eval_agent.utils.prompt_segmentation import segment_prompt
from .attention import load, memory_ranges, nll
from .build_supervision import write
from .trace import QWEN, TEMPORAL

MEMORY_INTRO = "Here is a relevant example from memory that may help you solve similar tasks:"


@dataclass
class Case:
    case_id: str
    diagnosis: str
    stable: bool
    critical_step: int
    expert_segment: int
    distractor_segment: int | None
    scores: Dict[int, float]
    average: float
    global_max: float
    prompt: str
    correct_response: str
    wrong_response: str


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower().replace("’", "'")


def extract(pattern: str, text: str, label: str) -> str:
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError(f"missing {label}")
    return match.group(1).strip()


def parse_agent_trajectory(block: str) -> Tuple[str, List[dict]]:
    markers = list(re.finditer(r"(?m)^(Assistant|Human):\s*", block))
    if not markers:
        raise ValueError("agent trajectory contains no turns")
    initial = block[: markers[0].start()].strip()
    turns: List[dict] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(block)
        value = block[marker.end() : end].strip()
        turns.append({"from": "gpt" if marker.group(1) == "Assistant" else "human", "value": value})
    if turns[0]["from"] != "gpt" or any(
        turn["from"] == turns[index - 1]["from"] for index, turn in enumerate(turns[1:], 1)
    ):
        raise ValueError("agent trajectory roles do not alternate")
    return initial, turns


def build_prompt(turns: Sequence[dict]) -> str:
    conv = get_conv_template("qwen-7b-chat")
    for turn in turns:
        role = conv.roles[0] if turn["from"] == "human" else conv.roles[1]
        conv.append_message(role, turn["value"])
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def instruction_prefix(reference_dir: Path, case_id: str) -> str:
    path = reference_dir / f"{case_id}.json"
    if not path.exists():
        candidates = sorted(reference_dir.glob("*.json"))
        if not candidates:
            raise ValueError("no reference trace available for instruction prefix")
        path = candidates[0]
    payload = json.loads(path.read_text(encoding="utf-8"))
    first_human = next(x["value"] for x in payload["conversations"] if x["from"] == "human")
    intro_end = first_human.index(MEMORY_INTRO) + len(MEMORY_INTRO)
    return first_human[:intro_end]


def parse_case(row: dict, conv_dir: Path, reference_dir: Path) -> Case:
    path = Path(row["source_path"]) if row.get("source_path") else conv_dir / row["source_file"]
    text = path.read_text(encoding="utf-8", errors="strict")
    case_id = path.stem
    agent_block = extract(
        r"\[Agent Action Trajectory\]\s*(.*?)\s*\[Successful Memory Trajectory \(Expert Trajectory\)\]",
        text,
        "agent trajectory",
    )
    memory = extract(
        r"\[Successful Memory Trajectory \(Expert Trajectory\)\]\s*(.*?)\s*"
        r"(?m:^(?:\*Task Description\*|\[Task Description\]|Task Description)\s*$)",
        text,
        "expert memory",
    )
    response = extract(
        r"\[(?:Analysis|Semantic Reflector) Response\]\s*(.*?)\s*=+\s*STAGE 2:",
        text,
        "analysis response",
    )
    wrong_action = extract(
        r"\[Erroneous Step\].*?Action:\s*(.*?)\s*\n\s*Failure Reason:", response, "wrong action"
    )
    correct_thought = extract(
        r"\[Corrected Step\].*?Correct Thought:\s*(.*?)\s*\nCorrect Action:",
        response,
        "correct thought",
    )
    correct_action = extract(
        r"\[Corrected Step\].*?Correct Action:\s*(.*?)\s*\n\s*\[Expert Trajectory Reference\]",
        response,
        "correct action",
    )
    # The updater logs the zero-based agent-step index (the surrounding display
    # calls preceding context items "Step 1", etc., which is easy to misread as
    # one-based numbering).
    critical_step = int(extract(r"Erroneous Step \(step\s*(\d+)\):", text, "critical step"))
    expert_segment = int(
        extract(
            r"(?:expert segment that should have been referenced |Expert Trajectory Reference\]\s*)\(segment\[(\d+)\]\)",
            text,
            "expert segment",
        )
    )
    scores = {
        int(index): float(score)
        for index, score in re.findall(
            r"attention score\[(\d+)\]:\s*([0-9.eE+-]+)", text, re.IGNORECASE
        )
    }
    average = float(
        extract(r"Calculate the average attention score:\s*([0-9.eE+-]+)", text, "average")
    )
    global_max = float(
        extract(
            r"Global maximum attention score in full matrix:\s*([0-9.eE+-]+)",
            text,
            "global maximum",
        )
    )
    high = {
        index
        for index, score in scores.items()
        if score > 1.5 * average and score > 0.5 * global_max
    }
    competitors = high - {expert_segment}
    distractor = max(competitors, key=lambda index: scores[index]) if competitors else None
    if row.get("forced_distractor_segment", "") != "":
        forced_distractor = int(row["forced_distractor_segment"])
        if forced_distractor not in competitors:
            raise ValueError(
                f"forced distractor {forced_distractor} is not a high non-expert segment"
            )
        distractor = forced_distractor

    initial, trajectory_turns = parse_agent_trajectory(agent_block)
    assistant_positions = [i for i, turn in enumerate(trajectory_turns) if turn["from"] == "gpt"]
    if not 0 <= critical_step < len(assistant_positions):
        raise ValueError(
            f"critical step {critical_step} outside {len(assistant_positions)} decisions"
        )
    turn_index = assistant_positions[critical_step]
    wrong_response = trajectory_turns[turn_index]["value"]
    if normalize(wrong_action) not in normalize(wrong_response):
        raise ValueError("localized wrong action does not match trajectory")
    # Use the original response verbatim as the negative target; the structured
    # analysis supplies the counterfactual positive response.
    correct_response = f"Thought: {correct_thought}\nAction: {correct_action}"

    first_human = (
        instruction_prefix(reference_dir, case_id)
        + "\n\n"
        + memory.strip()
        + "<s>\n\n---\n\nNow, here is the task.\n"
        + initial.strip()
    )
    prior_turns = [{"from": "human", "value": first_human}] + trajectory_turns[:turn_index]
    if prior_turns[-1]["from"] != "human" and critical_step != 0:
        raise ValueError("critical decision is not preceded by an observation")
    prompt = build_prompt(prior_turns)
    if sorted(scores) != list(range(len(scores))) or expert_segment not in scores:
        raise ValueError("Unaligned intended segment or score vector")
    diagnosis = (
        "distracted"
        if competitors
        else ("accessed_ineffective" if expert_segment in high else "missed")
    )
    if row["base_diagnosis"] != diagnosis:
        raise ValueError("Diagnosis mismatch")
    return Case(
        case_id=case_id,
        diagnosis=row["base_diagnosis"],
        stable=row["joint_grid_stable"].lower() == "true",
        critical_step=critical_step,
        expert_segment=expert_segment,
        distractor_segment=distractor,
        scores=scores,
        average=average,
        global_max=global_max,
        prompt=prompt,
        correct_response=correct_response,
        wrong_response=wrong_response,
    )


def action(text):
    matches = re.findall(r"(?im)^\s*Action:\s*([^\n<]+)", text)
    if not matches:
        raise ValueError("Missing Action line")
    return normalize(matches[-1]).rstrip(".")


def conflict(case):
    """Match the wrong action only among high-scoring, non-intended memory segments."""
    segments = segment_prompt(case.prompt, task_name="alfworld")[3:-1]
    if len(segments) != len(case.scores):
        raise ValueError(f"Memory alignment failed for {case.case_id}")
    candidates = [
        j
        for j, score in case.scores.items()
        if j != case.expert_segment
        and score > 1.5 * case.average
        and score > 0.5 * case.global_max
        and action(segments[j]) == action(case.wrong_response)
    ]
    return max(candidates, key=case.scores.get, default=None)


def operations(case, spans, boost):
    if len(spans) != len(case.scores):
        raise ValueError(f"Token span count differs from trace for {case.case_id}")
    expert, dist = case.expert_segment, case.distractor_segment

    def size(i):
        return spans[i][1] - spans[i][0]

    def keys(i):
        return range(*spans[i])

    yield "baseline", (), ()
    mask = (keys(expert), -math.inf)
    if case.diagnosis == "accessed_ineffective":
        yield "target_mask", QWEN, [mask]
        yield "target_mask_random_heads", TEMPORAL, [mask]
        return
    candidates = [j for j in range(len(spans)) if j not in (expert, dist)]
    if not candidates:
        raise ValueError(f"No matched control for {case.case_id}")
    control = min(candidates, key=lambda j: (abs(size(j) - size(expert)), j))
    raise_target = (keys(expert), math.log(boost))
    yield "target_boost", QWEN, [raise_target]
    if case.diagnosis == "missed":
        yield "control_segment_boost", QWEN, [(keys(control), math.log(boost))]
        yield "target_boost_random_heads", TEMPORAL, [raise_target]
    elif case.diagnosis == "distracted":
        suppress = (keys(dist), -math.inf)
        yield "distractor_mask", QWEN, [suppress]
        yield "distractor_mask_target_boost", QWEN, [suppress, raise_target]
        yield "control_segment_mask", QWEN, [(keys(control), -math.inf)]
        yield "distractor_mask_random_heads", TEMPORAL, [suppress]


def evaluate(cases, model, tok, boost):
    for case in cases:
        spans = memory_ranges(tok, case.prompt, "alfworld")
        print(case.case_id, case.diagnosis, flush=True)
        for op, heads, changes in operations(case, spans, boost):
            correct, wrong = (
                nll(model, tok, case.prompt, text, heads, changes)
                for text in (case.correct_response, case.wrong_response)
            )
            yield dict(
                case_id=case.case_id,
                diagnosis=case.diagnosis,
                operation=op,
                correct_nll=correct,
                wrong_nll=wrong,
                preference_margin=wrong - correct,
                expert_segment=case.expert_segment,
                distractor_segment=case.distractor_segment,
                critical_step=case.critical_step,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--conv", type=Path, required=True)
    p.add_argument(
        "--reference", type=Path, required=True, help="Traj directory for the instruction prefix"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--boost", type=float, default=4.0)
    p.add_argument("--include-unstable", action="store_true")
    p.add_argument("--limit-per-category", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not math.isfinite(args.boost) or args.boost <= 1:
        p.error("--boost must exceed one")
    selected, excluded, seen = [], {}, set()
    with args.cases.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["source_file"]
            if name in seen:
                raise ValueError(f"Duplicate case {name}")
            seen.add(name)
            if not args.include_unstable and row["joint_grid_stable"].lower() != "true":
                excluded[name] = "unstable"
                continue
            case = parse_case(row, args.conv, args.reference)
            if case.diagnosis == "distracted":
                j = conflict(case)
                if j is None:
                    excluded[name] = "no high action-conflict segment"
                    continue
                if row.get("forced_distractor_segment") and case.distractor_segment != j:
                    raise ValueError(f"Conflicting distractor label for {name}")
                case.distractor_segment = j
            if (
                args.limit_per_category
                and sum(x.diagnosis == case.diagnosis for x in selected) >= args.limit_per_category
            ):
                excluded[name] = "limit"
                continue
            selected.append(case)
    if not selected:
        raise ValueError("No eligible diagnoses")
    write(
        args.out / "selection.json",
        dict(
            selected=[x.case_id for x in selected],
            excluded=excluded,
            boost=args.boost,
            model=args.model,
        ),
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    for case in selected:
        list(operations(case, memory_ranges(tok, case.prompt, "alfworld"), args.boost))
    print(f"{len(selected)} eligible cases. Excluded {len(excluded)}.")
    if args.dry_run:
        return
    model, tok = load(args.model)
    if model.config.model_type != "qwen2":
        p.error("Figure 5 uses Qwen2.5-7B-Instruct")
    import pandas as pd
    from .statistics import diagnosis_summary

    df = pd.DataFrame(evaluate(selected, model, tok, args.boost))
    df.to_csv(args.out / "effects.csv", index=False)
    write(args.out / "summary.json", diagnosis_summary(df))


if __name__ == "__main__":
    main()
