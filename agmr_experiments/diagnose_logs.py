#!/usr/bin/env python3
"""Measure stability of AGMR's deterministic diagnosis rules to threshold changes."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def diagnosis(expert, scores, average, global_max, mean_multiplier=1.5, global_multiplier=0.5):
    high = {
        index
        for index, score in scores.items()
        if score > mean_multiplier * average and score > global_multiplier * global_max
    }
    if high - {expert}:
        return "distracted"
    if expert in high:
        return "accessed_ineffective"
    return "missed"


def wilson(successes, total, z=1.959963984540054):
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return center - half, center + half


def main():
    args = parse_args()
    parsed = {}
    skipped = []
    failed_files = 0
    for path_string in sorted(glob.glob(args.input_glob)):
        path = Path(path_string)
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not re.search(r"^Success:\s*False", text, re.MULTILINE):
            continue
        failed_files += 1
        expert_match = re.search(
            r"expert segment that should have been referenced \(segment\[(\d+)\]\)",
            text,
            re.IGNORECASE,
        ) or re.search(
            r"Expert Trajectory Reference\]\(segment\[(\d+)\]\)",
            text,
            re.IGNORECASE,
        )
        scores = {
            int(index): float(score)
            for index, score in re.findall(
                r"attention score\[(\d+)\]:\s*([0-9.eE+-]+)", text, re.IGNORECASE
            )
        }
        average_match = re.search(
            r"Calculate the average attention score:\s*([0-9.eE+-]+)",
            text,
            re.IGNORECASE,
        )
        global_match = re.search(
            r"Global maximum attention score in full matrix:\s*([0-9.eE+-]+)",
            text,
            re.IGNORECASE,
        )
        filename_match = re.match(r"(r\d+)_c\d+_(t\d+)", path.stem)
        if (
            not all((expert_match, scores, average_match, global_match))
            or int(expert_match.group(1)) not in scores
        ):
            skipped.append(path.name)
            continue
        run_id, task_id = filename_match.groups() if filename_match else ("single", path.stem)
        parsed.setdefault(
            (run_id, task_id),
            {
                "run_id": run_id,
                "task_id": task_id,
                "source_file": path.name,
                "expert_segment": int(expert_match.group(1)),
                "scores": scores,
                "average": float(average_match.group(1)),
                "global_max": float(global_match.group(1)),
            },
        )

    rows = []
    for case in parsed.values():
        base = diagnosis(
            case["expert_segment"], case["scores"], case["average"], case["global_max"]
        )
        grid_labels = {
            diagnosis(
                case["expert_segment"],
                case["scores"],
                case["average"],
                case["global_max"],
                1.5 * mean_factor,
                0.5 * global_factor,
            )
            for mean_factor in (0.9, 1.0, 1.1)
            for global_factor in (0.9, 1.0, 1.1)
        }
        mean_labels = {
            diagnosis(
                case["expert_segment"],
                case["scores"],
                case["average"],
                case["global_max"],
                1.5 * factor,
                0.5,
            )
            for factor in (0.9, 1.0, 1.1)
        }
        global_labels = {
            diagnosis(
                case["expert_segment"],
                case["scores"],
                case["average"],
                case["global_max"],
                1.5,
                0.5 * factor,
            )
            for factor in (0.9, 1.0, 1.1)
        }
        rows.append(
            {
                "run_id": case["run_id"],
                "task_id": case["task_id"],
                "source_file": case["source_file"],
                "base_diagnosis": base,
                "joint_grid_stable": len(grid_labels) == 1,
                "mean_threshold_stable": len(mean_labels) == 1,
                "global_threshold_stable": len(global_labels) == 1,
            }
        )

    if not rows:
        raise ValueError("No aligned failed decisions in the supplied logs")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    summary = {
        "failed_text_files": failed_files,
        "unique_parsed_failures": total,
        "skipped_files_without_complete_failure_prompt": len(skipped),
        "diagnosis_counts": {
            label: sum(row["base_diagnosis"] == label for row in rows)
            for label in ("accessed_ineffective", "missed", "distracted")
        },
    }
    for field in (
        "joint_grid_stable",
        "mean_threshold_stable",
        "global_threshold_stable",
    ):
        successes = sum(bool(row[field]) for row in rows)
        summary[field] = {
            "count": successes,
            "total": total,
            "proportion": successes / total,
            "wilson_95_ci": list(wilson(successes, total)),
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if skipped:
        (output_dir / "skipped.txt").write_text("\n".join(skipped), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
