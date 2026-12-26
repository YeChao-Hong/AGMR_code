"""Section 2.3. Replay successful trajectories and write all paired interventions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from eval_agent.agents.fastchat_agent import _compute_observation_excluded_token_ranges
from .attention import (
    SelectedHeadCapture,
    effective_indices,
    load,
    memory_ranges,
    nll,
    validate_heads,
)
from .build_supervision import read, write, prefix

# Historical circuits are evaluation parameters, never used to build supervision.
QWEN = [(17, 18), (17, 19), (19, 15), (19, 17), (19, 22)]
TEMPORAL = [(17, 2), (17, 5), (19, 27), (19, 19), (19, 3)]
FIXED = [(8, 25), (6, 27), (12, 24), (4, 16), (6, 26)]


def expand(heads):
    return [(layer + offset, h) for layer, h in heads for offset in (-1, 0, 1)]


def controls(heads, n):
    if set(heads) == set(QWEN):
        return TEMPORAL, FIXED
    import random

    rng = random.Random(20261109)
    used = {h for _, h in heads}
    random_heads = []
    for layer, _ in heads:
        h = rng.choice([i for i in range(n) if i not in used])
        used.add(h)
        random_heads.append((layer, h))
    return random_heads, random_heads


@torch.inference_mode()
def run_task(data, model, tok, selected, temporal, fixed, args):
    turns = data["conversations"]
    positions = [i for i, t in enumerate(turns) if t["from"] == "gpt"]
    prompts = [prefix(turns, i, args.backbone) for i in positions]
    ranges = memory_ranges(tok, prompts[0], args.task)
    if len(ranges) < 5:
        return None
    stored = data["meta"].get("normed_attention_matrix") if args.stored else None
    if args.stored and (
        np.shape(stored) != (len(positions), len(ranges)) or not np.isfinite(stored).all()
    ):
        raise ValueError("Missing or inconsistent pre-intervention utilization trace")
    trace = {"retrieval": [], "random": []}
    first = {}
    for i, prompt in enumerate(prompts):
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        count = ids.size(-1)
        groups = {"retrieval": selected, "random": temporal}
        active = set(temporal)
        if i == 0:
            active.update(fixed)
        if stored is None or i == 0:
            active.update(selected)
        with SelectedHeadCapture(model, count - 1, sorted(active)) as captured:
            model.model(input_ids=ids, use_cache=False)
        if set(captured.weights) != active:
            raise RuntimeError("Incomplete attention capture")
        if i == 0:
            # The first-decision experiment used full segments for both scores and masks.
            for name, heads in [("retrieval", selected), ("random", fixed)]:
                w = torch.stack([captured.weights[h] for h in heads])
                first[name] = [float(w[:, a:b].sum(-1).mean()) * count for a, b in ranges]
        excluded = _compute_observation_excluded_token_ranges(prompt, tok)
        for name, heads in groups.items():
            if name == "retrieval" and stored is not None:
                trace[name].append(stored[i])
            else:
                w = torch.stack([captured.weights[h] for h in heads])
                trace[name].append(
                    [
                        float(w[:, effective_indices(a, b, excluded)].sum(-1).mean()) * count
                        for a, b in ranges
                    ]
                )

    # Freeze max/min positions before computing any intervention outcome.
    rows = []
    jobs = []
    for label, predictor, circuit in [
        ("retrieval", "retrieval", selected),
        ("ret_selected", "retrieval", temporal),
        ("own_selected", "random", temporal),
    ]:
        for j, scores in enumerate(np.array(trace[predictor]).T):
            for policy, pick in [("max", np.argmax), ("min", np.argmin)]:
                i = int(pick(scores))
                jobs.append((label, policy, j, i, float(scores[i]), circuit))
    for name, heads in [("retrieval", selected), ("random", fixed)]:
        for j, score in enumerate(first[name]):
            jobs.append((name, "fixed", j, 0, score, expand(heads)))

    base, masked = {}, {}
    for label, policy, j, i, score, circuit in jobs:
        prompt, target = prompts[i], turns[positions[i]]["value"]
        if i not in base:
            if memory_ranges(tok, prompt, args.task) != ranges:
                raise ValueError("Memory moved during replay")
            base[i] = nll(model, tok, prompt, target)
        key = (i, j, tuple(circuit))
        if key not in masked:
            op = [(range(*ranges[j]), -float("inf"))]
            masked[key] = nll(model, tok, prompt, target, circuit, op)
        rows.append(
            dict(
                condition=label,
                policy=policy,
                segment_index=j,
                decision_index=i,
                utilization_score=score,
                baseline_nll=base[i],
                delta_nll=masked[key] - base[i],
                masked_nll=masked[key],
            )
        )
    return dict(trace=trace, first=first, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--task", choices=["alfworld", "sciworld"], default="alfworld")
    p.add_argument(
        "--heads", type=Path, help="heads.json from select_heads, defaults to paper Qwen"
    )
    p.add_argument("--stored", action="store_true", help="Use matching stored retrieval trace")
    p.add_argument(
        "--offset", type=int, default=0, help="Skip N eligible tasks in numeric ID order"
    )
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    model, tok = load(args.model)
    args.backbone = {"llama": "llama", "qwen2": "qwen"}[model.config.model_type]
    if not args.heads and args.backbone != "qwen":
        p.error("Supply --heads for Llama")
    selected = (
        [tuple(h) for h in read(args.heads)["attention_selected_heads"]] if args.heads else QWEN
    )
    if args.limit < 0 or args.offset < 0:
        p.error("Negative limits and offsets are invalid")
    if len(selected) != 5:
        p.error("The temporal protocol requires five heads")
    temporal, fixed = controls(selected, model.config.num_attention_heads)
    for heads in (selected, temporal, fixed, expand(selected), expand(fixed)):
        validate_heads(model, heads)
    sources = {}
    paths = sorted(
        (f for f in args.input.glob("*.json") if f.stem.replace("_", "").isdigit()),
        key=lambda f: tuple(map(int, f.stem.split("_"))),
    )
    for path in paths:
        data = read(path)
        if not data["meta"]["success"]:
            continue
        turns = data["conversations"]
        pos = next(i for i, x in enumerate(turns) if x["from"] == "gpt")
        if len(memory_ranges(tok, prefix(turns, pos, args.backbone), args.task)) >= 5:
            sources[path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()
    ids = list(sources)[args.offset :][: args.limit or None]
    if not ids:
        raise ValueError("No eligible trajectories")
    protocol = dict(
        model=args.model,
        task=args.task,
        selected=selected,
        temporal=temporal,
        fixed=fixed,
        stored=args.stored,
        sources={k: sources[k] for k in ids},
    )
    manifest = args.out / "protocol.json"
    if manifest.exists() and read(manifest) != json.loads(json.dumps(protocol)):
        raise ValueError("Inputs changed. Use a fresh output directory.")
    write(manifest, protocol)
    for k in ids:
        dest = args.out / "tasks" / (k + ".json")
        if dest.exists():
            continue
        print("Intervening on task", k, flush=True)
        data = read(args.input / (k + ".json"))
        write(dest, run_task(data, model, tok, selected, temporal, fixed, args))
    from .statistics import summarize

    summarize(args.out)


if __name__ == "__main__":
    main()
