#!/usr/bin/env python3
"""Empirical stability of retrieval-head selection without materializing T x T attention.

For every supervision pair, forward pre-hooks reconstruct only the last-query
attention row for every layer/head and sum its mass over the annotated support
tokens.  The resulting [example, layer, head] array supports exact bootstrap
and disjoint-subset selection analyses using the same additive score as AGMR.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--half-splits", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--max-memory", default="0:22000MiB,cpu:64GiB")
    parser.add_argument(
        "--span-mapping",
        choices=("offsets", "legacy_decode"),
        default="offsets",
        help=(
            "Map the annotated character span with tokenizer offsets, or exactly "
            "reproduce the cumulative single-token decode used by the original "
            "Llama retrieval-head discovery script."
        ),
    )
    return parser.parse_args()


def parse_max_memory(spec):
    result = {}
    for item in spec.split(","):
        key, value = item.split(":", 1)
        result[int(key) if key.isdigit() else key] = value
    return result


def support_token_indices(tokenizer, prompt: str, support: str, span_mapping: str):
    if not support.strip():
        raise ValueError("empty support")
    start = prompt.find(support)
    if start < 0:
        raise ValueError("key_context not found in formatted_prompt")
    end = start + len(support)
    if span_mapping == "legacy_decode":
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        token_texts = [tokenizer.decode([int(token_id)]) for token_id in encoded["input_ids"][0]]
        token_starts = []
        cursor = 0
        for token_text in token_texts:
            token_starts.append(cursor)
            cursor += len(token_text)
        indices = [
            idx
            for idx, (token_start, token_text) in enumerate(zip(token_starts, token_texts))
            if token_start + len(token_text) > start and token_start < end
        ]
        if not indices:
            raise ValueError("key_context maps to no tokens")
        return encoded, indices

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    # Some Llama fast-tokenizer versions return ``(start, start)`` for most
    # tokens.  The next token's start still supplies the correct right edge.
    effective_offsets = []
    for idx, (token_start, token_end) in enumerate(offsets):
        next_start = offsets[idx + 1][0] if idx + 1 < len(offsets) else len(prompt)
        effective_offsets.append((token_start, max(token_end, next_start)))
    indices = [
        idx
        for idx, (token_start, token_end) in enumerate(effective_offsets)
        if token_end > start and token_start < end
    ]
    if not indices:
        raise ValueError("key_context maps to no tokens")
    if support not in tokenizer.decode(encoded["input_ids"][0, indices], skip_special_tokens=False):
        raise ValueError("token span does not cover the annotated text")
    return encoded, indices


class Capture:
    def __init__(self, model, index_sets):
        self.model, self.index_sets = model, index_sets
        self.rows, self.handles = {}, []

    def __enter__(self):
        for index, layer in enumerate(self.model.model.layers):
            self.handles.append(
                layer.self_attn.register_forward_pre_hook(self.hook(index), with_kwargs=True)
            )
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def hook(self, layer_index):
        def capture(module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            positions = kwargs.get("position_embeddings")
            if hidden is None or positions is None:
                raise RuntimeError("Native hidden states / position embeddings unavailable")
            batch, seq_len, _ = hidden.shape
            heads, kv_heads = module.config.num_attention_heads, module.config.num_key_value_heads
            query = (
                module.q_proj(hidden).view(batch, seq_len, heads, module.head_dim).transpose(1, 2)
            )
            key = (
                module.k_proj(hidden)
                .view(batch, seq_len, kv_heads, module.head_dim)
                .transpose(1, 2)
            )
            query, key = apply_rotary_pos_emb(query, key, *positions)
            key = repeat_kv(key, heads // kv_heads)
            logits = torch.matmul(query[:, :, -1:, :], key.transpose(2, 3)) / math.sqrt(
                module.head_dim
            )
            mask = kwargs.get("attention_mask")
            if mask is not None:
                logits = logits + mask[:, :, -1:, :seq_len]
            weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
            self.rows[layer_index] = np.stack(
                [
                    weights[0, :, 0, indices].sum(dim=-1).detach().cpu().numpy()
                    if indices
                    else np.full(heads, np.nan, dtype=np.float32)
                    for indices in self.index_sets
                ]
            )

        return capture


def heads(scores, k=5):
    rank = np.argsort(-scores.reshape(-1), kind="stable")[:k]
    return [[int(x // scores.shape[-1]), int(x % scores.shape[-1])] for x in rank]


def top_set(scores, k):
    flat = scores.reshape(-1)
    selected = np.argsort(-flat, kind="stable")[:k]
    return frozenset(int(index) for index in selected)


def jaccard(left, right):
    return len(left & right) / len(left | right)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if len(dataset) < 2 or min(args.top_k, args.half_splits, args.bootstrap) < 1:
        raise ValueError("Need at least two cases and positive top-k and resampling counts")
    if len(set(str(x["task_id"]) for x in dataset)) != len(dataset):
        raise ValueError("Duplicate task IDs")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="balanced",
        max_memory=parse_max_memory(args.max_memory),
        attn_implementation="sdpa",
    )
    model.eval()
    embedding_device = model.model.embed_tokens.weight.device
    if model.config.model_type not in ("llama", "qwen2"):
        raise ValueError("Expected Qwen2.5 or Llama 3.1")

    example_scores = []
    task_ids = []
    for example_index, example in enumerate(dataset, 1):
        expected = {"llama": "<|begin_of_text|>", "qwen2": "<|im_start|>"}[model.config.model_type]
        if not example["formatted_prompt"].startswith(expected):
            raise ValueError(f"Unexpected chat template in case {example_index}")
        encoded, key_indices = support_token_indices(
            tokenizer,
            example["formatted_prompt"],
            example["key_context"],
            args.span_mapping,
        )
        encoded = {key: value.to(embedding_device) for key, value in encoded.items()}
        with torch.inference_mode(), Capture(model, [key_indices]) as capture:
            model.model(**encoded, use_cache=False, output_attentions=False, return_dict=True)
        if len(capture.rows) != len(model.model.layers):
            raise RuntimeError("incomplete layer capture")
        score = np.stack([capture.rows[i][0] for i in range(len(capture.rows))])
        if not np.isfinite(score).all():
            raise ValueError("Non-finite attention")
        example_scores.append(score)
        task_ids.append(str(example.get("task_id", example_index - 1)))
        print(f"example={example_index}/{len(dataset)} task={task_ids[-1]}", flush=True)

    scores = np.stack(example_scores)
    np.savez_compressed(
        output_dir / "per_example_head_scores.npz",
        scores=scores,
        task_ids=np.asarray(task_ids),
    )
    n_examples, n_layers, n_heads = scores.shape
    if args.top_k > n_layers * n_heads:
        raise ValueError("top-k exceeds the number of heads")
    scores = scores.astype(np.float64)
    totals = scores.sum(axis=0)
    full = top_set(totals, args.top_k)
    ranking = heads(totals, n_layers * n_heads)
    (output_dir / "ranking.json").write_text(
        json.dumps(
            [{"layer": layer, "head": h, "score": float(totals[layer, h])} for layer, h in ranking],
            indent=2,
        )
        + "\n"
    )
    (output_dir / "heads.json").write_text(
        json.dumps({"attention_selected_heads": ranking[: args.top_k]}) + "\n"
    )

    bootstrap_jaccard = []
    bootstrap_exact = []
    for _ in range(args.bootstrap):
        indices = rng.integers(0, n_examples, size=n_examples)
        selected = top_set(scores[indices].sum(axis=0), args.top_k)
        bootstrap_jaccard.append(jaccard(selected, full))
        bootstrap_exact.append(selected == full)

    half_jaccard = []
    half_overlap_count = []
    for _ in range(args.half_splits):
        permutation = rng.permutation(n_examples)
        split = n_examples // 2
        left = top_set(scores[permutation[:split]].sum(axis=0), args.top_k)
        right = top_set(scores[permutation[split:]].sum(axis=0), args.top_k)
        half_jaccard.append(jaccard(left, right))
        half_overlap_count.append(len(left & right))

    subset_results = []
    for fraction in (0.25, 0.5, 0.75):
        count = max(1, round(fraction * n_examples))
        values = []
        for _ in range(args.half_splits):
            indices = rng.choice(n_examples, size=count, replace=False)
            values.append(jaccard(top_set(scores[indices].sum(axis=0), args.top_k), full))
        subset_results.append(
            {
                "fraction": fraction,
                "examples": count,
                "mean_jaccard": float(np.mean(values)),
                "ci": [float(x) for x in np.quantile(values, [0.025, 0.975])],
            }
        )

    result = {
        "model": args.model,
        "dataset": args.dataset,
        "span_mapping": args.span_mapping,
        "examples": n_examples,
        "layers": n_layers,
        "heads_per_layer": n_heads,
        "top_k": args.top_k,
        "full_top_heads": ranking[: args.top_k],
        "bootstrap": {
            "replicates": args.bootstrap,
            "mean_jaccard": float(np.mean(bootstrap_jaccard)),
            "jaccard_ci": [float(x) for x in np.quantile(bootstrap_jaccard, [0.025, 0.975])],
            "exact_set_probability": float(np.mean(bootstrap_exact)),
        },
        "disjoint_halves": {
            "replicates": args.half_splits,
            "mean_jaccard": float(np.mean(half_jaccard)),
            "jaccard_ci": [float(x) for x in np.quantile(half_jaccard, [0.025, 0.975])],
            "mean_overlap_count": float(np.mean(half_overlap_count)),
        },
        "subsets_vs_full": subset_results,
    }
    (output_dir / "stability.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
