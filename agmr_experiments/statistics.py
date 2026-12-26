"""Aggregate paired temporal effects and first-decision effects. Bootstrap whole tasks."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .build_supervision import read, write


def ci(x):
    return np.nanquantile(x, [0.025, 0.975], axis=0).T.tolist()


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def temporal(df, draws, seed):
    def select(policy):
        return df[df.policy == policy].set_index(["task_id", "segment_index"]).sort_index()

    high, low = select("max"), select("min")
    if high.empty or not high.index.is_unique or not high.index.equals(low.index):
        raise ValueError("Unpaired temporal conditions")
    a, b = high.delta_nll.abs(), low.delta_nll.abs()
    u = high.utilization_score - low.utilization_score
    gap = a - b
    if u.min() < -1e-8:
        raise ValueError("Negative utilization gap")
    table = pd.DataFrame({"a": a, "b": b, "gap": gap, "count": 1})
    groups = table.groupby(level=0).sum()
    n = len(groups)
    idx = np.random.default_rng(seed).integers(0, n, (draws, n))
    ha, lb, diff, count = groups.to_numpy()[idx].sum(1).T
    q = np.floor((rankdata(u) - 0.5) * 5 / len(u)).astype(int)

    def by_bin(v):
        return (
            v.groupby([v.index.get_level_values(0), q])
            .sum()
            .unstack()
            .reindex(columns=range(5), fill_value=0)
            .fillna(0)
            .to_numpy()
        )

    sums, sizes = by_bin(gap), by_bin(table["count"])
    rho = u.corr(gap, method="spearman") if min(u.nunique(), gap.nunique()) > 1 else None
    return dict(
        tasks=n,
        segments=len(a),
        maximum=a.mean(),
        minimum=b.mean(),
        ratio=float(ratio(a.mean(), b.mean())),
        ratio_ci=ci(ratio(ha, lb)),
        gap=gap.mean(),
        gap_ci=ci(diff / count),
        raw_spearman=rho,
        positive_task_fraction=(groups.gap > 0).mean(),
        gap_quintiles=ratio(sums.sum(0), sizes.sum(0)).tolist(),
        gap_quintiles_ci=ci(ratio(sums[idx].sum(1), sizes[idx].sum(1))),
    )


def fixed(df, draws, seed):
    if df.empty or df.duplicated(["task_id", "segment_index"]).any():
        raise ValueError("Missing or duplicate fixed-decision measurements")
    ranks = df.groupby("task_id").utilization_score.rank(pct=True)
    bins = np.ceil(ranks * 5 - 1e-12).astype(int)
    effect = df.delta_nll.abs()
    table = effect.groupby([df.task_id, bins]).mean().unstack().reindex(columns=range(1, 6))
    idx = np.random.default_rng(seed).integers(0, len(table), (draws, len(table)))
    boot = np.nanmean(table.to_numpy()[idx], axis=1)
    means = table.mean().to_numpy()
    return dict(
        tasks=len(table),
        segments=len(df),
        quintiles=means.tolist(),
        quintiles_ci=ci(boot),
        gap=means[-1] - means[0],
        gap_ci=ci(boot[:, -1] - boot[:, 0]),
    )


def analyze(df, fixed_skip=0, draws=10000):
    if df.empty or not np.isfinite(df[["delta_nll", "utilization_score"]]).all().all():
        raise ValueError("Missing or non-finite measurements")
    keys = ["task_id", "segment_index"]
    expected = None
    for label in ["retrieval", "ret_selected", "own_selected"]:
        for policy in ["max", "min"]:
            cur = df[(df.policy == policy) & (df.condition == label)].set_index(keys).sort_index()
            if expected is None:
                expected = cur.index
            if not cur.index.equals(expected) or not cur.index.is_unique:
                raise ValueError("Unmatched temporal segment coverage")
    first = df[df.policy == "fixed"]
    keep = sorted(set(first.task_id), key=lambda t: tuple(map(int, str(t).split("_"))))[fixed_skip:]
    first = first[first.task_id.isin(keep)]
    for label in ["retrieval", "random"]:
        sub = first[first.condition == label].set_index(keys).sort_index()
        if not sub.index.equals(expected[expected.get_level_values(0).isin(keep)]):
            raise ValueError("Unmatched fixed-decision segments")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Empty bins in tiny smoke tests.
        result = {
            "temporal": {
                label: temporal(df[df.condition == label], draws, 20260909)
                for label in ["retrieval", "ret_selected", "own_selected"]
            },
            "fixed": {
                label: fixed(first[first.condition == label], draws, 20260908)
                for label in ["retrieval", "random"]
            },
        }

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return None if isinstance(obj, float) and not np.isfinite(obj) else obj

    return clean(result)


def diagnosis_summary(frame):
    summary = {}
    for label, part in frame.groupby("diagnosis"):
        correct = -part.pivot(index="case_id", columns="operation", values="correct_nll")
        wrong = -part.pivot(index="case_id", columns="operation", values="wrong_nll")
        expected = {
            "accessed_ineffective": {"baseline", "target_mask", "target_mask_random_heads"},
            "missed": {
                "baseline",
                "target_boost",
                "control_segment_boost",
                "target_boost_random_heads",
            },
            "distracted": {
                "baseline",
                "target_boost",
                "distractor_mask",
                "distractor_mask_target_boost",
                "control_segment_mask",
                "distractor_mask_random_heads",
            },
        }[label]
        if (
            set(correct.columns) != expected
            or not np.isfinite([correct.values, wrong.values]).all()
        ):
            raise ValueError(f"Incomplete operation coverage for {label}")
        dc = correct.sub(correct.baseline, axis=0)
        dw = wrong.sub(wrong.baseline, axis=0)
        stats = dict(cases=len(correct), mean_delta_margin=(dc - dw).mean().to_dict())
        if label == "accessed_ineffective":
            c, w = dc.target_mask, dw.target_mask
            stats.update(
                both_down=int(((c < 0) & (w < 0)).sum()),
                toward_error=int((c < w).sum()),
                correct_down_wrong_up=int(((c < 0) & (w > 0)).sum()),
                correct_up_wrong_down=int(((c > 0) & (w < 0)).sum()),
                both_up=int(((c > 0) & (w > 0)).sum()),
            )
        summary[label] = stats
    return summary


def summarize(out, fixed_skip=0):
    rows = []
    for task in read(out / "protocol.json")["sources"]:
        data = read(out / "tasks" / f"{task}.json")
        rows.extend(dict(r, task_id=task) for r in data["rows"])
    df = pd.DataFrame(rows)
    result = analyze(df, fixed_skip)
    df.to_csv(out / "effects.csv", index=False)
    write(out / ("summary.json" if not fixed_skip else f"summary_skip{fixed_skip}.json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--fixed-skip", type=int, default=0)
    args = p.parse_args()
    print(json.dumps(summarize(args.out, args.fixed_skip), indent=2))
