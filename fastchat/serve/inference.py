"""Inference for FastChat models."""
import abc
import gc
import json
import math
import os
import sys
import time
from typing import Iterable, Optional, Dict, List, Tuple
import warnings

import psutil
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    LlamaTokenizer,
    LlamaForCausalLM,
    AutoModel,
    AutoModelForSeq2SeqLM,
    T5Tokenizer,
    AutoConfig,
)
from transformers.generation.logits_process import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from fastchat.conversation import get_conv_template, SeparatorStyle
from fastchat.model.model_adapter import (
    load_model,
    get_conversation_template,
    get_generate_stream_function,
)
from fastchat.modules.awq import AWQConfig
from fastchat.modules.gptq import GptqConfig
from fastchat.modules.exllama import ExllamaConfig
from fastchat.modules.xfastertransformer import XftConfig
from fastchat.utils import is_partial_stop, is_sentence_complete, get_context_length
from fastchat.serve.attention_hook import AttentionHook, compute_segment_attention_from_hooks

import logging
logger = logging.getLogger("inference")

DEFAULT_SELECTED_HEADS: List[Tuple[int, int]] = [
    (17, 18),
    (17, 19),
    (19, 15),
    (19, 17),
    (19, 22),
]


def _normalize_token_ranges(ranges) -> List[Tuple[int, int]]:
    normalized: List[Tuple[int, int]] = []
    if not ranges:
        return normalized
    for item in ranges:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        try:
            start = int(item[0])
            end = int(item[1])
        except (TypeError, ValueError):
            continue
        if end > start:
            normalized.append((start, end))
    return normalized


def _normalize_selected_heads(selected_heads) -> List[Tuple[int, int]]:
    normalized: List[Tuple[int, int]] = []
    if not selected_heads:
        return normalized
    for item in selected_heads:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        try:
            layer_idx = int(item[0])
            head_idx = int(item[1])
        except (TypeError, ValueError):
            continue
        if layer_idx >= 0 and head_idx >= 0:
            normalized.append((layer_idx, head_idx))
    return normalized


def _build_included_mask(
    seq_len: int,
    excluded_token_ranges: Optional[List[Tuple[int, int]]] = None,
    device=None,
):
    if not excluded_token_ranges:
        return None
    mask = torch.ones(seq_len, dtype=torch.bool, device=device)
    for start, end in excluded_token_ranges:
        clamped_start = max(0, min(start, seq_len))
        clamped_end = max(clamped_start, min(end, seq_len))
        if clamped_end > clamped_start:
            mask[clamped_start:clamped_end] = False
    return mask


def _compute_segment_attention(
    attentions,
    segment_ranges,
    excluded_token_ranges=None,
    selected_heads: Optional[List[Tuple[int, int]]] = None,
):
    """
    Compute average attention from the last token to each semantic segment.

    Args:
        attentions: tuple of attention tensors, one per layer
                   Each tensor shape: (batch_size, num_heads, seq_len, seq_len)
        segment_ranges: list of (start, end) tuples defining semantic segments

    Returns:
        list of floats: average attention to each segment
    """
    segment_attentions, _ = _compute_segment_and_per_head_attention(
        attentions=attentions,
        segment_ranges=segment_ranges,
        excluded_token_ranges=excluded_token_ranges,
        selected_heads=selected_heads,
    )
    return segment_attentions


def _compute_segment_and_per_head_attention(
    attentions,
    segment_ranges,
    excluded_token_ranges=None,
    selected_heads: Optional[List[Tuple[int, int]]] = None,
):
    """Compute segment attention and optional per-head segment scores from out.attentions."""
    if (
        not attentions
        or not segment_ranges
        or attentions[0] is None
    ):
        return [], {}

    # attentions is a tuple of (batch, heads, seq_len, seq_len) tensors
    all_layers_attn = torch.stack([attn[0] for attn in attentions])  # (num_layers, num_heads, seq_len, seq_len)
    num_layers = all_layers_attn.shape[0]
    num_heads = all_layers_attn.shape[1]

    excluded_token_ranges = _normalize_token_ranges(excluded_token_ranges)
    seq_len = all_layers_attn.shape[-1]

    # Verify that segment_ranges cover all tokens without overlap
    covered_tokens = set()
    for start, end in segment_ranges:
        for i in range(start, end):
            if i in covered_tokens:
                logger.warning(f"Token {i} is covered by multiple segments!")
            covered_tokens.add(i)

    if len(covered_tokens) != seq_len:
        logger.warning(f"Segments cover {len(covered_tokens)} tokens but sequence has {seq_len} tokens")

    included_mask = _build_included_mask(
        seq_len, excluded_token_ranges, device=all_layers_attn.device
    )

    def _segment_sum(attn_vec: torch.Tensor, start: int, end: int) -> float:
        start = max(0, min(start, seq_len))
        end = max(start, min(end, seq_len))
        if end <= start:
            return 0.0
        segment_slice = attn_vec[start:end]
        if included_mask is not None:
            segment_slice = segment_slice[included_mask[start:end]]
        return segment_slice.sum().item()

    selected_head_vectors = []
    per_head_scores = {}
    if selected_heads:
        for layer_idx, head_idx in selected_heads:
            if layer_idx < num_layers and head_idx < num_heads:
                head_vec = all_layers_attn[layer_idx, head_idx, -1, :]
                selected_head_vectors.append(head_vec)
                per_head_scores[(layer_idx, head_idx)] = [
                    _segment_sum(head_vec, start, end)
                    for start, end in segment_ranges
                ]

    if selected_head_vectors:
        # Average only over requested heads.
        last_token_attn = torch.stack(selected_head_vectors, dim=0).mean(dim=0)
    else:
        if selected_heads:
            logger.warning(
                "No valid selected_heads found in out.attentions; falling back to all-layer/all-head average."
            )
        # Average across all layers and heads when no specific heads are requested.
        avg_attn = all_layers_attn.mean(dim=(0, 1))  # (seq_len, seq_len)
        last_token_attn = avg_attn[-1, :]

    # Compute summed attention to each segment
    segment_attentions = [
        _segment_sum(last_token_attn, start, end)
        for start, end in segment_ranges
    ]

    total_attention = sum(segment_attentions)
    if included_mask is None and abs(total_attention - 1.0) > 0.01:
        logger.warning(
            f"Total attention across segments: {total_attention:.4f} (expected 1.0)"
        )
    else:
        if included_mask is None:
            logger.info(f"Total attention across segments: {total_attention:.4f} ✓")
        else:
            logger.info(
                f"Total attention across segments after exclusions: {total_attention:.4f}"
            )

    return segment_attentions, per_head_scores


def _try_set_model_attention_impl(model, impl: str) -> bool:
    """Best-effort switch for model attention implementation."""
    setter = getattr(model, "set_attn_implementation", None)
    if callable(setter):
        try:
            setter(impl)
            return True
        except Exception:
            return False

    # Fallback for older/custom model wrappers.
    try:
        if hasattr(model, "config"):
            if hasattr(model.config, "_attn_implementation"):
                model.config._attn_implementation = impl
                return True
            if hasattr(model.config, "attn_implementation"):
                model.config.attn_implementation = impl
                return True
    except Exception:
        return False
    return False


def _get_model_attention_impl(model) -> Optional[str]:
    """Best-effort read of current model attention implementation."""
    try:
        if hasattr(model, "config"):
            if hasattr(model.config, "_attn_implementation"):
                return str(model.config._attn_implementation)
            if hasattr(model.config, "attn_implementation"):
                return str(model.config.attn_implementation)
    except Exception:
        return None
    return None


class _AttentionHookCleanupGuard:
    """Best-effort cleanup guard for hook lifecycle across interrupted streams."""

    def __init__(self, attention_hook, model):
        self._attention_hook = attention_hook
        self._model = model
        self._closed = False

    def close(self):
        if self._closed:
            return
        self._closed = True

        hook = self._attention_hook
        model = self._model
        self._attention_hook = None
        self._model = None

        if hook is None or model is None:
            return

        try:
            hook.clear()
            hook.restore_model_forwards(model)
            hook.remove_hooks()
            hook.hidden_states_cache.clear()
        except Exception as exc:
            logger.warning("Attention hook cleanup failed: %s", exc)

    def __del__(self):
        self.close()


def prepare_logits_processor(
    temperature: float, repetition_penalty: float, top_p: float, top_k: int
) -> LogitsProcessorList:
    processor_list = LogitsProcessorList()
    # TemperatureLogitsWarper doesn't accept 0.0, 1.0 makes it a no-op so we skip two cases.
    if temperature >= 1e-5 and temperature != 1.0:
        processor_list.append(TemperatureLogitsWarper(temperature))
    if repetition_penalty > 1.0:
        processor_list.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))
    if 1e-8 <= top_p < 1.0:
        processor_list.append(TopPLogitsWarper(top_p))
    if top_k > 0:
        processor_list.append(TopKLogitsWarper(top_k))
    return processor_list


@torch.inference_mode()
def generate_stream(
    model,
    tokenizer,
    params: Dict,
    device: str,
    context_len: int,
    stream_interval: int = 2,
    judge_sent_end: bool = False,
):
    if hasattr(model, "device"):
        device = model.device

    # Read parameters
    prompt = params["prompt"]
    len_prompt = len(prompt)
    temperature = float(params.get("temperature", 1.0))
    repetition_penalty = float(params.get("repetition_penalty", 1.0))
    top_p = float(params.get("top_p", 1.0))
    top_k = int(params.get("top_k", -1))  # -1 means disable
    max_new_tokens = int(params.get("max_new_tokens", 256))
    logprobs = params.get("logprobs", None)  # FIXME: Support logprobs>1.
    echo = bool(params.get("echo", True))
    stop_str = params.get("stop", None)
    stop_token_ids = params.get("stop_token_ids", None) or []
    if tokenizer.eos_token_id not in stop_token_ids:
        stop_token_ids.append(tokenizer.eos_token_id)

    # Attention tracking parameters
    return_attentions = params.get("return_attentions", False)
    segment_ranges = params.get("segment_ranges", None)
    excluded_token_ranges = _normalize_token_ranges(
        params.get("excluded_token_ranges", None)
    )
    use_attention_hooks = params.get("use_attention_hooks", True)  # Default to using hooks
    selected_heads = _normalize_selected_heads(params.get("selected_heads", None))
    if not selected_heads:
        selected_heads = DEFAULT_SELECTED_HEADS

    # logger.info(f"[INFERENCE] Received params: return_attentions={return_attentions}, segment_ranges={segment_ranges}, use_hooks={use_attention_hooks}")

    # Setup attention hooks if requested
    attention_hook = None
    hook_cleanup_guard = None
    if return_attentions and segment_ranges and use_attention_hooks:
        # logger.info("[INFERENCE] Setting up attention hooks...")
        # Temporarily enable debug logging for attention_hook
        attention_hook_logger = logging.getLogger("attention_hook")
        original_level = attention_hook_logger.level
        attention_hook_logger.setLevel(logging.DEBUG)

        # Specify which heads to track: (layer, head) pairs
        attention_hook = AttentionHook(selected_heads=selected_heads)
        attention_hook.register_hooks(model)
        attention_hook.enable()
        hook_cleanup_guard = _AttentionHookCleanupGuard(attention_hook, model)

        # logger.info(f"[INFERENCE] Attention hooks enabled for specific heads: {selected_heads}")

    logits_processor = prepare_logits_processor(
        temperature, repetition_penalty, top_p, top_k
    )
    input_ids = tokenizer(prompt).input_ids

    if model.config.is_encoder_decoder:
        max_src_len = context_len
    else:  # truncate
        max_src_len = context_len - max_new_tokens - 1

    input_ids = input_ids[-max_src_len:]
    output_ids = list(input_ids)
    input_echo_len = len(input_ids)

    if model.config.is_encoder_decoder:
        if logprobs is not None:  # FIXME: Support logprobs for encoder-decoder models.
            raise NotImplementedError
        encoder_output = model.encoder(
            input_ids=torch.as_tensor([input_ids], device=device)
        )[0]
        start_ids = torch.as_tensor(
            [[model.generation_config.decoder_start_token_id]],
            dtype=torch.int64,
            device=device,
        )
    else:
        start_ids = torch.as_tensor([input_ids], device=device)

    past_key_values = out = None
    token_logprobs = [None]  # The first token has no logprobs.
    sent_interrupt = False
    finish_reason = None
    stopped = False
    segment_attention = None  # Will store attention vector if requested
    per_head_attention = None  # Will store per-head attention if requested
    prompt_token_count = input_echo_len  # Store prompt token count
    attention_computed = False  # Flag to ensure we only compute once
    for i in range(max_new_tokens):
        if i == 0:  # prefill
            if model.config.is_encoder_decoder:
                out = model.decoder(
                    input_ids=start_ids,
                    encoder_hidden_states=encoder_output,
                    use_cache=True,
                )
                logits = model.lm_head(out[0])
            else:
                # Decide whether to use hooks or output_attentions
                if attention_hook is not None:
                    # Using hooks - don't need output_attentions
                    # logger.info(f"[INFERENCE] Prefill stage: using attention hooks")
                    out = model(
                        input_ids=start_ids,
                        use_cache=True,
                        output_attentions=False  # Hooks will capture attention
                    )
                    logits = out.logits

                    # Compute segment attention from hooks (ONLY ONCE during prefill)
                    if not attention_computed:
                        # logger.info(f"[INFERENCE] Computing segment attention from hooks...")
                        result = compute_segment_attention_from_hooks(
                            attention_hook,
                            segment_ranges,
                            excluded_token_ranges=excluded_token_ranges,
                            return_per_head=True  # Request per-head attention data
                        )
                        segment_attention, per_head_attention = result
                        attention_computed = True
                        print(f"[INFERENCE DEBUG] Computed segment_attention: {len(segment_attention) if segment_attention else 0} segments")
                        print(f"[INFERENCE DEBUG] Computed per_head_attention: {len(per_head_attention) if per_head_attention else 0} heads")
                        # if segment_attention:
                        #     logger.info(f"[INFERENCE] Computed segment_attention from hooks: {segment_attention}")
                        # else:
                        #     logger.warning(f"[INFERENCE] Failed to compute segment attention from hooks")

                        # Clear attention data immediately after computation
                        attention_hook.clear()
                        attention_hook.hidden_states_cache.clear()
                        # Disable hook to prevent further computation during decoding
                        attention_hook.disable()

                elif return_attentions and segment_ranges:
                    # output_attentions path: single prefill forward
                    # Uses the same forward output for attention + logits + KV cache.
                    if not attention_computed:
                        original_attn_impl = _get_model_attention_impl(model)
                        switched_to_eager = False
                        if original_attn_impl not in ("eager", "eager_paged", "flex_attention"):
                            switched_to_eager = _try_set_model_attention_impl(model, "eager")
                            if not switched_to_eager:
                                logger.warning(
                                    "Failed to switch model to eager attention implementation for "
                                    "attention prefill; output_attentions may be unavailable."
                                )
                        try:
                            out = model(
                                input_ids=start_ids,
                                use_cache=True,
                                output_attentions=True,
                            )
                            logits = out.logits
                            if out.attentions and out.attentions[0] is not None:
                                (
                                    segment_attention,
                                    per_head_attention,
                                ) = _compute_segment_and_per_head_attention(
                                    out.attentions,
                                    segment_ranges,
                                    excluded_token_ranges=excluded_token_ranges,
                                    selected_heads=selected_heads,
                                )
                                print(
                                    f"[INFERENCE DEBUG] Computed segment_attention from out.attentions: "
                                    f"{len(segment_attention)} segments"
                                )
                                if per_head_attention:
                                    print(
                                        f"[INFERENCE DEBUG] Computed per_head_attention from out.attentions: "
                                        f"{len(per_head_attention)} heads"
                                    )
                                else:
                                    print(
                                        "[INFERENCE DEBUG] per_head_attention empty in out.attentions path"
                                    )
                            else:
                                logger.warning(
                                    "output_attentions returned empty while use_attention_hooks=False. "
                                    "segment_attention will be empty for this step."
                                )
                                segment_attention = []
                                per_head_attention = None
                            attention_computed = True
                        finally:
                            if switched_to_eager and original_attn_impl and original_attn_impl != "eager":
                                _try_set_model_attention_impl(model, original_attn_impl)
                    else:
                        out = model(
                            input_ids=start_ids,
                            use_cache=True,
                            output_attentions=False,
                        )
                        logits = out.logits
                else:
                    # Normal generation without attention tracking
                    out = model(
                        input_ids=start_ids,
                        use_cache=True,
                        output_attentions=False
                    )
                    logits = out.logits

            past_key_values = out.past_key_values

            if logprobs is not None:
                # Prefull logprobs for the prompt.
                shift_input_ids = start_ids[..., 1:].contiguous()
                shift_logits = logits[..., :-1, :].contiguous()
                shift_logits = torch.log_softmax(shift_logits, dim=-1).tolist()
                for label_id, logit in zip(
                    shift_input_ids[0].tolist(), shift_logits[0]
                ):
                    token_logprobs.append(logit[label_id])
        else:  # decoding
            if model.config.is_encoder_decoder:
                out = model.decoder(
                    input_ids=torch.as_tensor(
                        [[token] if not sent_interrupt else output_ids],
                        device=device,
                    ),
                    encoder_hidden_states=encoder_output,
                    use_cache=True,
                    past_key_values=past_key_values if not sent_interrupt else None,
                )
                sent_interrupt = False

                logits = model.lm_head(out[0])
            else:
                out = model(
                    input_ids=torch.as_tensor(
                        [[token] if not sent_interrupt else output_ids],
                        device=device,
                    ),
                    use_cache=True,
                    past_key_values=past_key_values if not sent_interrupt else None,
                )
                sent_interrupt = False
                logits = out.logits
            past_key_values = out.past_key_values

        if logits_processor:
            if repetition_penalty > 1.0:
                tmp_output_ids = torch.as_tensor([output_ids], device=logits.device)
            else:
                tmp_output_ids = None
            last_token_logits = logits_processor(tmp_output_ids, logits[:, -1, :])[0]
        else:
            last_token_logits = logits[0, -1, :]

        if device == "mps":
            # Switch to CPU by avoiding some bugs in mps backend.
            last_token_logits = last_token_logits.float().to("cpu")

        if temperature < 1e-5 or top_p < 1e-8:  # greedy
            _, indices = torch.topk(last_token_logits, 2)
            tokens = [int(index) for index in indices.tolist()]
        else:
            probs = torch.softmax(last_token_logits, dim=-1)
            indices = torch.multinomial(probs, num_samples=2)
            tokens = [int(token) for token in indices.tolist()]
        token = tokens[0]
        output_ids.append(token)
        if logprobs is not None:
            # Cannot use last_token_logits because logprobs is based on raw logits.
            token_logprobs.append(
                torch.log_softmax(logits[0, -1, :], dim=-1)[token].tolist()
            )

        if token in stop_token_ids:
            stopped = True
        else:
            stopped = False

        # Yield the output tokens
        if i % stream_interval == 0 or i == max_new_tokens - 1 or stopped:
            if echo:
                tmp_output_ids = output_ids
                rfind_start = len_prompt
            else:
                tmp_output_ids = output_ids[input_echo_len:]
                rfind_start = 0

            output = tokenizer.decode(
                tmp_output_ids,
                skip_special_tokens=True,
                spaces_between_special_tokens=False,
                clean_up_tokenization_spaces=True,
            )
            ret_logprobs = None
            if logprobs is not None:
                ret_logprobs = {
                    "text_offset": [],
                    "tokens": [
                        tokenizer.decode(token)
                        for token in (
                            output_ids if echo else output_ids[input_echo_len:]
                        )
                    ],
                    "token_logprobs": token_logprobs
                    if echo
                    else token_logprobs[input_echo_len:],
                    "top_logprobs": [{}]
                    * len(token_logprobs if echo else token_logprobs[input_echo_len:]),
                }
                # Compute text_offset
                curr_pos = 0
                for text in ret_logprobs["tokens"]:
                    ret_logprobs["text_offset"].append(curr_pos)
                    curr_pos += len(text)

            # TODO: For the issue of incomplete sentences interrupting output, apply a patch and others can also modify it to a more elegant way
            if judge_sent_end and stopped and not is_sentence_complete(output):
                if len(tokens) > 1:
                    token = tokens[1]
                    output_ids[-1] = token
                else:
                    output_ids.pop()
                stopped = False
                sent_interrupt = True

            partially_stopped = False
            if stop_str:
                if isinstance(stop_str, str):
                    pos = output.rfind(stop_str, rfind_start)
                    if pos != -1:
                        output = output[:pos]
                        stopped = True
                    else:
                        partially_stopped = is_partial_stop(output, stop_str)
                elif isinstance(stop_str, Iterable):
                    for each_stop in stop_str:
                        pos = output.rfind(each_stop, rfind_start)
                        if pos != -1:
                            output = output[:pos]
                            stopped = True
                            break
                        else:
                            partially_stopped = is_partial_stop(output, each_stop)
                            if partially_stopped:
                                break
                else:
                    raise ValueError("Invalid stop field type.")

            # Prevent yielding partial stop sequence
            if not partially_stopped:
                result = {
                    "text": output,
                    "logprobs": ret_logprobs,
                    "usage": {
                        "prompt_tokens": input_echo_len,
                        "completion_tokens": i,
                        "total_tokens": input_echo_len + i,
                    },
                    "finish_reason": None,
                }
                # Only add segment attention to the FINAL result (when stopped or at max tokens)
                # Don't add it to intermediate streaming chunks
                yield result

        if stopped:
            break

    # Finish stream event, which contains finish reason
    else:
        finish_reason = "length"

    if stopped:
        finish_reason = "stop"

    final_result = {
        "text": output,
        "logprobs": ret_logprobs,
        "usage": {
            "prompt_tokens": input_echo_len,
            "completion_tokens": i,
            "total_tokens": input_echo_len + i,
        },
        "finish_reason": finish_reason,
    }
    # Add segment attention if computed
    if segment_attention is not None:
        final_result["segment_attention"] = segment_attention
        print(f"[INFERENCE DEBUG] Added segment_attention to final_result")
    # Add per-head attention if computed
    if per_head_attention is not None:
        # Convert tuple keys to string keys for JSON serialization
        per_head_attention_serializable = {
            f"layer_{layer}_head_{head}": scores
            for (layer, head), scores in per_head_attention.items()
        }
        final_result["per_head_attention"] = per_head_attention_serializable
        final_result["prompt_token_count"] = prompt_token_count
        print(f"[INFERENCE DEBUG] Added per_head_attention to final_result with {len(per_head_attention_serializable)} heads")
        print(f"[INFERENCE DEBUG] Added prompt_token_count: {prompt_token_count}")
    else:
        print(f"[INFERENCE DEBUG] per_head_attention is None, not adding to final_result")
    yield final_result

    # Clean up hooks and restore model
    if hook_cleanup_guard is not None:
        hook_cleanup_guard.close()
        hook_cleanup_guard = None

    # Clean
    del past_key_values, out
    gc.collect()
    torch.cuda.empty_cache()
    if device == "xpu":
        torch.xpu.empty_cache()
    if device == "npu":
        torch.npu.empty_cache()


class ChatIO(abc.ABC):
    @abc.abstractmethod
    def prompt_for_input(self, role: str) -> str:
        """Prompt for input from a role."""

    @abc.abstractmethod
    def prompt_for_output(self, role: str):
        """Prompt for output from a role."""

    @abc.abstractmethod
    def stream_output(self, output_stream):
        """Stream output."""

    @abc.abstractmethod
    def print_output(self, text: str):
        """Print output."""


def chat_loop(
    model_path: str,
    device: str,
    num_gpus: int,
    max_gpu_memory: str,
    dtype: Optional[torch.dtype],
    load_8bit: bool,
    cpu_offloading: bool,
    conv_template: Optional[str],
    conv_system_msg: Optional[str],
    temperature: float,
    repetition_penalty: float,
    max_new_tokens: int,
    chatio: ChatIO,
    gptq_config: Optional[GptqConfig] = None,
    awq_config: Optional[AWQConfig] = None,
    exllama_config: Optional[ExllamaConfig] = None,
    xft_config: Optional[XftConfig] = None,
    revision: str = "main",
    judge_sent_end: bool = True,
    debug: bool = True,
    history: bool = True,
):
    # Model
    model, tokenizer = load_model(
        model_path,
        device=device,
        num_gpus=num_gpus,
        max_gpu_memory=max_gpu_memory,
        dtype=dtype,
        load_8bit=load_8bit,
        cpu_offloading=cpu_offloading,
        gptq_config=gptq_config,
        awq_config=awq_config,
        exllama_config=exllama_config,
        xft_config=xft_config,
        revision=revision,
        debug=debug,
    )
    generate_stream_func = get_generate_stream_function(model, model_path)

    model_type = str(type(model)).lower()
    is_t5 = "t5" in model_type
    is_codet5p = "codet5p" in model_type
    is_xft = "xft" in model_type

    # Hardcode T5's default repetition penalty to be 1.2
    if is_t5 and repetition_penalty == 1.0:
        repetition_penalty = 1.2

    # Set context length
    context_len = get_context_length(model.config)

    # Chat
    def new_chat():
        if conv_template:
            conv = get_conv_template(conv_template)
        else:
            conv = get_conversation_template(model_path)
        if conv_system_msg is not None:
            conv.set_system_message(conv_system_msg)
        return conv

    def reload_conv(conv):
        """
        Reprints the conversation from the start.
        """
        for message in conv.messages[conv.offset :]:
            chatio.prompt_for_output(message[0])
            chatio.print_output(message[1])

    conv = None

    while True:
        if not history or not conv:
            conv = new_chat()

        try:
            inp = chatio.prompt_for_input(conv.roles[0])
        except EOFError:
            inp = ""

        if inp == "!!exit" or not inp:
            print("exit...")
            break
        elif inp == "!!reset":
            print("resetting...")
            conv = new_chat()
            continue
        elif inp == "!!remove":
            print("removing last message...")
            if len(conv.messages) > conv.offset:
                # Assistant
                if conv.messages[-1][0] == conv.roles[1]:
                    conv.messages.pop()
                # User
                if conv.messages[-1][0] == conv.roles[0]:
                    conv.messages.pop()
                reload_conv(conv)
            else:
                print("No messages to remove.")
            continue
        elif inp == "!!regen":
            print("regenerating last message...")
            if len(conv.messages) > conv.offset:
                # Assistant
                if conv.messages[-1][0] == conv.roles[1]:
                    conv.messages.pop()
                # User
                if conv.messages[-1][0] == conv.roles[0]:
                    reload_conv(conv)
                    # Set inp to previous message
                    inp = conv.messages.pop()[1]
                else:
                    # Shouldn't happen in normal circumstances
                    print("No user message to regenerate from.")
                    continue
            else:
                print("No messages to regenerate.")
                continue
        elif inp.startswith("!!save"):
            args = inp.split(" ", 1)

            if len(args) != 2:
                print("usage: !!save <filename>")
                continue
            else:
                filename = args[1]

            # Add .json if extension not present
            if not "." in filename:
                filename += ".json"

            print("saving...", filename)
            with open(filename, "w") as outfile:
                json.dump(conv.dict(), outfile)
            continue
        elif inp.startswith("!!load"):
            args = inp.split(" ", 1)

            if len(args) != 2:
                print("usage: !!load <filename>")
                continue
            else:
                filename = args[1]

            # Check if file exists and add .json if needed
            if not os.path.exists(filename):
                if (not filename.endswith(".json")) and os.path.exists(
                    filename + ".json"
                ):
                    filename += ".json"
                else:
                    print("file not found:", filename)
                    continue

            print("loading...", filename)
            with open(filename, "r") as infile:
                new_conv = json.load(infile)

            conv = get_conv_template(new_conv["template_name"])
            conv.set_system_message(new_conv["system_message"])
            conv.messages = new_conv["messages"]
            reload_conv(conv)
            continue

        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        if is_codet5p:  # codet5p is a code completion model.
            prompt = inp

        gen_params = {
            "model": model_path,
            "prompt": prompt,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
            "max_new_tokens": max_new_tokens,
            "stop": conv.stop_str,
            "stop_token_ids": conv.stop_token_ids,
            "echo": False,
        }

        try:
            chatio.prompt_for_output(conv.roles[1])
            output_stream = generate_stream_func(
                model,
                tokenizer,
                gen_params,
                device,
                context_len=context_len,
                judge_sent_end=judge_sent_end,
            )
            t = time.time()
            outputs = chatio.stream_output(output_stream)
            duration = time.time() - t
            conv.update_last_message(outputs.strip())

            if debug:
                num_tokens = len(tokenizer.encode(outputs))
                msg = {
                    "conv_template": conv.name,
                    "prompt": prompt,
                    "outputs": outputs,
                    "speed (token/s)": round(num_tokens / duration, 2),
                }
                print(f"\n{msg}\n")

        except KeyboardInterrupt:
            print("stopped generation.")
            # If generation didn't finish
            if conv.messages[-1][1] is None:
                conv.messages.pop()
                # Remove last user message, so there isn't a double up
                if conv.messages[-1][0] == conv.roles[0]:
                    conv.messages.pop()

                reload_conv(conv)
