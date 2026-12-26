"""Boundary attention and response-only pre-softmax interventions for unpadded batch size one."""

from collections import defaultdict
from contextlib import nullcontext
import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from eval_agent.utils.prompt_segmentation import get_segment_token_ranges, segment_prompt


def load(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map={"": device},
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).eval()
    if model.config.model_type not in {"qwen2", "llama"}:
        raise ValueError("Expected Qwen2.5 or Llama 3.1")
    return model, tokenizer


def validate_heads(model, heads):
    if not heads or len(heads) != len(set(heads)):
        raise ValueError("Empty or duplicate head set")
    for layer, head in heads:
        if not (
            0 <= layer < model.config.num_hidden_layers
            and 0 <= head < model.config.num_attention_heads
        ):
            raise ValueError(f"Invalid head {(layer, head)}")


def memory_ranges(tokenizer, prompt, task):
    segments = segment_prompt(prompt, task_name=task)
    ranges = get_segment_token_ranges(prompt, segments, tokenizer)[3:-1]
    if not ranges or any(a >= b for a, b in ranges):
        raise ValueError("Expected a complete, segmented AGMR memory prompt")
    return ranges


def effective_indices(
    start: int,
    end: int,
    excluded_ranges: Sequence[Sequence[int]],
) -> List[int]:
    keep = []
    for token_idx in range(start, end):
        if not any(exc_start <= token_idx < exc_end for exc_start, exc_end in excluded_ranges):
            keep.append(token_idx)
    return keep


class SelectedHeadCapture:
    """Compute exact post-RoPE last-query attention only for selected heads."""

    def __init__(self, model, query_index: int, heads: Sequence[Tuple[int, int]]):
        validate_heads(model, heads)
        self.model = model
        self.query_index = query_index
        self.heads = tuple(heads)
        self.by_layer: Dict[int, List[int]] = defaultdict(list)
        for layer, head in self.heads:
            self.by_layer[layer].append(head)
        self.weights: Dict[Tuple[int, int], torch.Tensor] = {}
        self.handles = []

    def __enter__(self):
        for layer_idx, heads in self.by_layer.items():
            module = self.model.model.layers[layer_idx].self_attn
            handle = module.register_forward_pre_hook(
                self._make_hook(layer_idx, heads), with_kwargs=True
            )
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _make_hook(self, layer_idx: int, heads: Sequence[int]):
        def hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if hidden is None:
                raise RuntimeError("attention pre-hook did not receive hidden_states")

            prefix_len = self.query_index + 1
            hidden = hidden[:, :prefix_len, :]
            query, key, _ = attention_qkv(module, hidden, kwargs)
            scores = torch.matmul(query[:, :, -1:, :], key.transpose(2, 3)) / math.sqrt(
                module.head_dim
            )
            weights = F.softmax(scores, dim=-1, dtype=torch.float32)
            for head_idx in heads:
                self.weights[(layer_idx, head_idx)] = weights[0, head_idx, 0].detach().cpu()

        return hook


def attention_qkv(module, hidden: torch.Tensor, kwargs: dict):
    """Use model-supplied rotary embeddings, including Llama 3.1 frequency scaling."""
    batch_size, seq_len, _ = hidden.shape
    num_heads = getattr(module, "num_heads", module.config.num_attention_heads)
    num_kv_heads = getattr(module, "num_key_value_heads", module.config.num_key_value_heads)
    groups = num_heads // num_kv_heads
    query = (
        module.q_proj(hidden).view(batch_size, seq_len, num_heads, module.head_dim).transpose(1, 2)
    )
    key = (
        module.k_proj(hidden)
        .view(batch_size, seq_len, num_kv_heads, module.head_dim)
        .transpose(1, 2)
    )
    value = (
        module.v_proj(hidden)
        .view(batch_size, seq_len, num_kv_heads, module.head_dim)
        .transpose(1, 2)
    )
    position_embeddings = kwargs.get("position_embeddings")

    if position_embeddings is None:
        raise RuntimeError("Missing native RoPE tensors. Use transformers 4.51.3.")
    cos, sin = (tensor[:, :seq_len] for tensor in position_embeddings)
    query, key = apply_rotary_pos_emb(query, key, cos, sin)
    return query, repeat_kv(key, groups), repeat_kv(value, groups)


class SelectedHeadMultiEdgeBias:
    """Apply multiple key-span logit biases simultaneously in selected heads."""

    def __init__(
        self,
        model,
        interventions: Sequence[Tuple[Sequence[int], float]],
        first_query_index: int,
        heads: Sequence[Tuple[int, int]],
    ):
        validate_heads(model, heads)
        self.model = model
        self.interventions = [(list(indices), bias) for indices, bias in interventions]
        self.first_query_index = first_query_index
        self.by_layer: Dict[int, List[int]] = defaultdict(list)
        for layer, head in heads:
            self.by_layer[layer].append(head)
        self.handles = []

    def __enter__(self):
        for layer, heads in self.by_layer.items():
            module = self.model.model.layers[layer].self_attn
            self.handles.append(
                module.register_forward_hook(self._make_hook(heads), with_kwargs=True)
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _make_hook(self, selected_heads: Sequence[int]):
        def hook(module, args, kwargs, output):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            batch, seq_len, _ = hidden.shape
            query, key, value = attention_qkv(module, hidden, kwargs)
            start = self.first_query_index
            query_slice = query[:, :, start:, :]
            scores = torch.matmul(query_slice, key.transpose(2, 3)) / math.sqrt(module.head_dim)
            attention_mask = kwargs.get("attention_mask")
            if attention_mask is not None:
                scores = scores + attention_mask[:, :, start:seq_len, :seq_len]
            else:
                qpos = torch.arange(start, seq_len, device=scores.device)[:, None]
                kpos = torch.arange(seq_len, device=scores.device)[None, :]
                scores = scores.masked_fill(kpos > qpos, torch.finfo(scores.dtype).min)
            original = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
            shifted = scores.clone()
            for token_indices, bias in self.interventions:
                for head in selected_heads:
                    shifted[:, head, :, token_indices] += bias
            modified = F.softmax(shifted, dim=-1, dtype=torch.float32).to(query.dtype)
            selected_delta = torch.matmul(
                modified[:, selected_heads] - original[:, selected_heads],
                value[:, selected_heads],
            )
            delta = torch.zeros_like(query_slice)
            delta[:, selected_heads] = selected_delta
            delta = (
                delta.transpose(1, 2)
                .contiguous()
                .reshape(batch, seq_len - start, query.shape[1] * module.head_dim)
            )
            projected = F.linear(delta, module.o_proj.weight)
            if isinstance(output, tuple):
                result = list(output)
                first = output[0].clone()
                first[:, start:, :] += projected
                result[0] = first
                return tuple(result)
            result = output.clone()
            result[:, start:, :] += projected
            return result

        return hook


def target_nll(
    model, tokenizer, embedding_device, prompt: str, target: str, intervention_factory=None
) -> Tuple[float, int, int]:
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    full_ids = tokenizer(prompt + target, return_tensors="pt", add_special_tokens=False).input_ids
    prompt_len = prompt_ids.shape[-1]
    if not torch.equal(prompt_ids, full_ids[:, :prompt_len]):
        raise RuntimeError("target concatenation changed prompt tokenization")
    target_ids = full_ids[:, prompt_len:]
    if target_ids.numel() == 0:
        raise RuntimeError("empty target")
    full_ids = full_ids.to(embedding_device)
    target_ids = target_ids.to(embedding_device)
    embeddings = model.model.embed_tokens(full_ids)
    attention_mask = torch.ones(embeddings.shape[:2], dtype=torch.long, device=embedding_device)
    context = intervention_factory(prompt_len - 1) if intervention_factory else nullcontext()
    with context:
        outputs = model.model(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
        )
    target_len = target_ids.shape[-1]
    predictors = outputs.last_hidden_state[:, prompt_len - 1 : prompt_len + target_len - 1]
    logits = model.lm_head(predictors).float()
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target_ids.to(logits.device).reshape(-1),
        reduction="mean",
    )
    value = float(loss.detach().cpu())
    del full_ids, target_ids, embeddings, attention_mask, outputs, predictors, logits, loss
    return value, prompt_len, target_len


@torch.inference_mode()
def nll(model, tokenizer, prompt, target, heads=(), operations=()):
    factory = None
    if operations:

        def factory(start):
            return SelectedHeadMultiEdgeBias(model, operations, start, heads)

    return target_nll(
        model, tokenizer, model.model.embed_tokens.weight.device, prompt, target, factory
    )[0]
