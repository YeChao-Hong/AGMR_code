"""Recompute Table 1 and Figures 3–5 from per-intervention scores, without model inference."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build_supervision import read, write
from .statistics import analyze, diagnosis_summary


def points(ax, values, bounds, name, color):
    x = np.arange(1, 6)
    low, high = np.array(bounds, dtype=float).T
    ax.plot(x, values, "o-", label=name, color=color)
    ax.fill_between(x, low, high, color=color, alpha=0.14)
    ax.set_xticks(x)
    ax.set_xlabel("Quintile")


def report(out, trace_path, diagnosis_path, skip):
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(trace_path)
    ids = sorted(df.task_id.unique())
    if not 0 <= skip < len(ids):
        raise ValueError("The development split must leave at least one evaluation task")
    all_tasks = analyze(df)
    heldout = analyze(df[df.task_id.isin(ids[skip:])]) if skip else all_tasks
    write(
        out / "trace_summary.json",
        {"all": all_tasks, "after_skip": heldout, "skipped_task_ids": [str(x) for x in ids[:skip]]},
    )
    records = []
    for scope, data in [("all", all_tasks), ("after_skip", heldout)]:
        for condition, stats in data["temporal"].items():
            records.append({"scope": scope, "condition": condition, **stats})
    pd.DataFrame(records).to_csv(out / "table1.csv", index=False)

    blue, orange = "#185E9E", "#BE5127"
    fig, (ax, corr, fixed) = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    temporal = heldout["temporal"]
    ret = temporal["retrieval"]
    points(ax, ret["gap_quintiles"], ret["gap_quintiles_ci"], "Retrieval", blue)
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.set(xlabel="Utilization-gap quintile", ylabel="Mean sensitivity gap", title="Same segment")
    corr.bar(
        ["Ret.", "Rand.\nret.-sel.", "Rand.\nown-sel."],
        [v["raw_spearman"] if v["raw_spearman"] is not None else np.nan for v in temporal.values()],
        color=[blue, orange, orange],
    )
    corr.set(title="Gap association", ylabel="Spearman correlation")
    for key, color in [("retrieval", blue), ("random", orange)]:
        item = heldout["fixed"][key]
        points(fixed, item["quintiles"], item["quintiles_ci"], key.title(), color)
    fixed.set(
        xlabel="Utilization quintile", ylabel="Mean absolute change in NLL", title="First decision"
    )
    fixed.legend(frameon=False)
    fig.savefig(out / "figures3_4.pdf")
    plt.close(fig)

    dg = pd.read_csv(diagnosis_path)
    result = diagnosis_summary(dg)
    write(out / "diagnosis_summary.json", result)
    if len(result) < 3:
        print("Only a subset of diagnoses was supplied, skipping the three-panel plot.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    accessed = dg[dg.diagnosis == "accessed_ineffective"]
    for op, color, label in [
        ("target_mask", blue, "Retrieval"),
        ("target_mask_random_heads", orange, "Random"),
    ]:

        def delta(field):
            values = accessed.pivot(index="case_id", columns="operation", values=field)
            return values.baseline - values[op]

        axes[0].scatter(delta("correct_nll"), delta("wrong_nll"), color=color, label=label, s=18)
    axes[0].axline((0, 0), slope=1, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set(title="Accessed but ineffective", xlabel="Correct Δ log p", ylabel="Wrong Δ log p")
    axes[0].legend(frameon=False)
    for ax, key, names, ops in [
        (
            axes[1],
            "missed",
            ["Boost", "Other", "Random"],
            ["target_boost", "control_segment_boost", "target_boost_random_heads"],
        ),
        (
            axes[2],
            "distracted",
            ["Mask", "Boost", "Both", "Other", "Random"],
            [
                "distractor_mask",
                "target_boost",
                "distractor_mask_target_boost",
                "control_segment_mask",
                "distractor_mask_random_heads",
            ],
        ),
    ]:
        vals = result[key]["mean_delta_margin"]
        ax.bar(names, [vals[k] for k in ops], color=[blue] * (len(ops) - 2) + [orange] * 2)
        ax.tick_params(axis="x", labelrotation=25)
        ax.set(title=key.title(), ylabel="Mean preference change")
    fig.savefig(out / "figure5.pdf")
    plt.close(fig)


def plot_group(out, folder):
    labels = ["icl", "traj", "retrieval", "random"]
    scores = []
    ids = None
    for condition in labels:
        root = folder / condition
        trials = {
            p.stem: read(p)["meta"]
            for p in (root / "trials").glob("*.json")
            if p.stem.replace("_", "").isdigit()
        }
        if not trials or (ids is not None and set(trials) != ids):
            raise ValueError("Need matching trial IDs across the four group conditions")
        ids = set(trials)
        scores.append(read(root / "summary.json")["mean_x100"])
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    ax.bar(["ICL", "Traj", "Mask selected", "Mask random"], scores, color="#185E9E")
    ax.set_ylabel("Performance × 100")
    fig.savefig(out / "figure2_setting.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--trace", type=Path, help="Trace effects.csv")
    p.add_argument("--diagnosis", type=Path, help="Diagnosis effects.csv")
    p.add_argument("--skip", type=int, help="Number of development tasks in the trace")
    p.add_argument("--group", type=Path, help="Directory containing icl, traj, retrieval, random")
    args = p.parse_args()
    archive = Path(__file__).with_name("measurements")
    skip = args.skip if args.skip is not None else (0 if args.trace else 45)
    report(
        args.out,
        args.trace or archive / "trace.csv.gz",
        args.diagnosis or archive / "diagnosis.csv",
        skip,
    )
    if args.group:
        plot_group(args.out, args.group)


if __name__ == "__main__":
    main()
