"""
Alternative attention tracking using hooks.
Supports MHA / GQA / MQA (Qwen2, LLaMA, Mistral, etc.)
"""

import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
import math

_PATCHED_FORWARD_ATTR = "_is_attention_hook_patched"
_ORIGINAL_FORWARD_ATTR = "_attention_hook_original_forward"
_MODULE_HOOK_HANDLES_ATTR = "_attention_hook_forward_handles"


class AttentionHook:
    def __init__(self, model_type: str = "llama", selected_heads: Optional[List[Tuple[int, int]]] = None):
        """
        Args:
            model_type: Type of model architecture
            selected_heads: List of (layer_idx, head_idx) tuples to compute attention for.
                          If None, compute average over all layers and heads.
                          Example: [(17, 14), (17, 18), (17, 19), (19, 15), (19, 17), (19, 22)]
        """
        self.model_type = model_type
        self.selected_heads = selected_heads
        self.attention_weights = []
        self.hooks = []
        self.layer_names = []
        self.hidden_states_cache = {}
        self.enabled = False
        self.layer_idx_map = {}  # Map layer_name to layer_idx
        self.original_forwards = {}  # Store original forward methods for restoration

        if selected_heads:
            print(f"[AttentionHook] Will compute attention for specific heads: {selected_heads}")
        else:
            print(f"[AttentionHook] Will compute attention averaged over all layers and heads")

    def register_hooks(self, model):
        self.attention_weights.clear()
        self.hooks.clear()
        self.layer_names.clear()
        self.hidden_states_cache.clear()
        self.layer_idx_map.clear()
        self.original_forwards.clear()

        attention_layer_patterns = ["self_attn", "attention", "attn"]

        layer_idx = 0
        for name, module in model.named_modules():
            if not any(p in name.lower() for p in attention_layer_patterns):
                continue

            # skip leaf modules
            if len(list(module.children())) == 0:
                continue

            # Extract layer index from name (e.g., "model.layers.17.self_attn" -> 17)
            import re
            match = re.search(r'layers\.(\d+)\.', name)
            if match:
                layer_idx = int(match.group(1))
                self.layer_idx_map[name] = layer_idx

            stale_handles = getattr(module, _MODULE_HOOK_HANDLES_ATTR, None)
            if stale_handles:
                for stale_handle in stale_handles:
                    try:
                        stale_handle.remove()
                    except Exception:
                        pass
                stale_handles.clear()

            # Always bind patched forward to the CURRENT hook instance.
            # This prevents stale closures after interrupted requests.
            orig_forward = getattr(module, _ORIGINAL_FORWARD_ATTR, None)
            if orig_forward is None:
                orig_forward = getattr(module.forward, _ORIGINAL_FORWARD_ATTR, None)
            if orig_forward is None:
                orig_forward = module.forward
            setattr(module, _ORIGINAL_FORWARD_ATTR, orig_forward)
            self.original_forwards[name] = orig_forward

            def make_patched_forward(orig_forward_fn, layer_name):
                def patched_forward(hidden_states, *args, **kwargs):
                    self.hidden_states_cache[layer_name] = hidden_states
                    return orig_forward_fn(hidden_states, *args, **kwargs)
                patched_forward._is_attention_hook_patched = True
                patched_forward._attention_hook_original_forward = orig_forward_fn
                return patched_forward

            module.forward = make_patched_forward(orig_forward, name)

            hook = module.register_forward_hook(self._make_attention_hook(name))
            self.hooks.append(hook)
            self.layer_names.append(name)
            module_handles = getattr(module, _MODULE_HOOK_HANDLES_ATTR, None)
            if module_handles is None:
                module_handles = []
                setattr(module, _MODULE_HOOK_HANDLES_ATTR, module_handles)
            module_handles.append(hook)

        self.enabled = True

    def _make_attention_hook(self, layer_name: str):
        def hook_fn(module, input, output):
            if not self.enabled:
                return

            try:
                if layer_name not in self.hidden_states_cache:
                    return

                hidden_states = self.hidden_states_cache[layer_name]
                B, T, _ = hidden_states.shape

                # ---- 必须存在 Q / K projection ----
                if not (hasattr(module, "q_proj") and hasattr(module, "k_proj")):
                    return

                if not hasattr(module, "head_dim"):
                    return

                head_dim = module.head_dim

                query = module.q_proj(hidden_states)
                key = module.k_proj(hidden_states)

                # ---- resolve head numbers ----
                num_q_heads = None
                num_kv_heads = None

                if hasattr(module, "config"):
                    num_q_heads = getattr(module.config, "num_attention_heads", None)
                    num_kv_heads = getattr(module.config, "num_key_value_heads", None)

                if num_q_heads is None:
                    num_q_heads = query.shape[-1] // head_dim

                if num_kv_heads is None:
                    num_kv_heads = key.shape[-1] // head_dim

                # ---- reshape ----
                query = query.view(B, T, num_q_heads, head_dim).transpose(1, 2)
                key = key.view(B, T, num_kv_heads, head_dim).transpose(1, 2)

                # ---- GQA / MQA support ----
                if num_q_heads != num_kv_heads:
                    repeat_factor = num_q_heads // num_kv_heads
                    key = key.repeat_interleave(repeat_factor, dim=1)

                # ---- attention ----
                attn_scores = torch.matmul(
                    query, key.transpose(-2, -1)
                ) / math.sqrt(head_dim)

                if getattr(module, "is_causal", False):
                    causal_mask = torch.triu(
                        torch.ones(T, T, device=attn_scores.device, dtype=torch.bool),
                        diagonal=1,
                    )
                    attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))

                attn_weights = F.softmax(attn_scores, dim=-1)

                # If selected_heads is specified, only keep those heads
                if self.selected_heads is not None:
                    current_layer_idx = self.layer_idx_map.get(layer_name, -1)
                    # Filter heads for this layer
                    selected_head_indices = [
                        head_idx for layer_idx, head_idx in self.selected_heads
                        if layer_idx == current_layer_idx
                    ]

                    if selected_head_indices:
                        # Only keep selected heads: (B, num_selected_heads, T, T)
                        attn_weights = attn_weights[:, selected_head_indices, :, :]
                        # Store with layer info for later processing
                        self.attention_weights.append({
                            'layer_idx': current_layer_idx,
                            'head_indices': selected_head_indices,
                            'weights': attn_weights.detach().cpu()
                        })
                    # If no heads selected for this layer, don't store anything
                else:
                    # Store all heads
                    self.attention_weights.append(attn_weights.detach().cpu())

            except Exception:
                # 静默失败，防止 hook 影响主流程
                return

        return hook_fn

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def remove_hooks(self):
        """Remove hooks and restore original forward methods."""
        # Remove forward hooks
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

        # Restore original forward methods
        # We need to get the model reference to restore forwards
        # Since we don't store model reference, we'll mark for cleanup
        # The actual restoration will happen in a separate method
        self.layer_names.clear()
        self.enabled = False

    def restore_model_forwards(self, model):
        """Restore original forward methods to the model.

        This should be called before remove_hooks() to properly clean up.
        """
        for name, module in model.named_modules():
            orig_forward = self.original_forwards.get(name)
            if orig_forward is None:
                orig_forward = getattr(module, _ORIGINAL_FORWARD_ATTR, None)

            if orig_forward is not None and getattr(module.forward, _PATCHED_FORWARD_ATTR, False):
                module.forward = orig_forward
                print(f"[AttentionHook] Restored original forward for {name}")

            module_handles = getattr(module, _MODULE_HOOK_HANDLES_ATTR, None)
            if module_handles:
                for handle in module_handles:
                    try:
                        handle.remove()
                    except Exception:
                        pass
                module_handles.clear()

        self.original_forwards.clear()

    def get_attention_weights(self) -> List[torch.Tensor]:
        return self.attention_weights

    def clear(self):
        self.attention_weights.clear()


# ============================================================
# Segment attention computation
# ============================================================

def compute_segment_attention_from_hooks(
    attention_hook: AttentionHook,
    segment_ranges: List[Tuple[int, int]],
    excluded_token_ranges: Optional[List[Tuple[int, int]]] = None,
    return_per_head: bool = False,
) -> List[float]:
    """
    Compute segment attention scores.

    Args:
        attention_hook: The attention hook containing captured attention weights
        segment_ranges: List of (start, end) token ranges for each segment
        excluded_token_ranges: Optional token ranges [start, end) excluded from
                               attention aggregation (e.g. Observation tokens).
        return_per_head: If True, return (averaged_scores, per_head_scores_dict)
                        If False, return only averaged_scores (default behavior)

    Returns:
        If return_per_head=False: List of averaged attention scores per segment
        If return_per_head=True: Tuple of (averaged_scores, per_head_scores_dict)
            where per_head_scores_dict = {
                (layer_idx, head_idx): [score_seg1, score_seg2, ...],
                ...
            }
    """

    attns = attention_hook.get_attention_weights()
    if not attns or not segment_ranges:
        return [] if not return_per_head else ([], {})

    normalized_excluded_ranges: List[Tuple[int, int]] = []
    if excluded_token_ranges:
        for item in excluded_token_ranges:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            try:
                start = int(item[0])
                end = int(item[1])
            except (TypeError, ValueError):
                continue
            if end > start:
                normalized_excluded_ranges.append((start, end))

    def build_included_mask(length: int, device) -> Optional[torch.Tensor]:
        if not normalized_excluded_ranges:
            return None
        mask = torch.ones(length, dtype=torch.bool, device=device)
        for start, end in normalized_excluded_ranges:
            clamped_start = max(0, min(start, length))
            clamped_end = max(clamped_start, min(end, length))
            if clamped_end > clamped_start:
                mask[clamped_start:clamped_end] = False
        return mask

    def sum_segment_attention(
        attn_vec: torch.Tensor,
        start: int,
        end: int,
        included_mask: Optional[torch.Tensor],
    ) -> float:
        length = attn_vec.shape[0]
        start = max(0, min(start, length))
        end = max(start, min(end, length))
        if end <= start:
            return 0.0
        seg = attn_vec[start:end]
        if included_mask is not None:
            seg = seg[included_mask[start:end]]
        return seg.sum().item()

    per_head_scores = {}  # Will store {(layer_idx, head_idx): [seg1_score, seg2_score, ...]}

    # Check if we have selected heads (dict format) or all heads (tensor format)
    if isinstance(attns[0], dict):
        # Selected heads mode: attns is list of dicts with 'layer_idx', 'head_indices', 'weights'
        print(f"[compute_segment_attention] Computing attention for {len(attns)} selected head groups")

        # Collect all attention tensors
        all_attn_tensors = []
        for item in attns:
            layer_idx = item['layer_idx']
            head_indices = item['head_indices']
            weights = item['weights']  # (B, num_selected_heads, T, T)
            print(f"  Layer {layer_idx}, heads {head_indices}: shape {weights.shape}")

            # If return_per_head, compute per-head segment scores
            if return_per_head:
                # weights shape: (B, num_heads, T, T)
                # We want last token attention: weights[0, :, -1, :]  -> (num_heads, T)
                last_token_attn_per_head = weights[0, :, -1, :]  # (num_heads, T)
                T = last_token_attn_per_head.shape[1]

                for head_local_idx, head_global_idx in enumerate(head_indices):
                    head_attn = last_token_attn_per_head[head_local_idx]  # (T,)
                    included_mask = build_included_mask(T, device=head_attn.device)
                    head_segment_scores = []

                    for start, end in segment_ranges:
                        score = sum_segment_attention(
                            head_attn, start, end, included_mask
                        )
                        head_segment_scores.append(score)

                    per_head_scores[(layer_idx, head_global_idx)] = head_segment_scores

            all_attn_tensors.append(weights)

        # CORRECTED: Sum all heads with equal weight (1/total_heads for each head)
        # First, extract last token attention for each head and sum them
        total_heads = sum(len(item['head_indices']) for item in attns)
        print(f"[compute_segment_attention] Total heads: {total_heads}")

        # Initialize accumulator for summed attention
        summed_last_token_attn = None

        for item in attns:
            weights = item['weights']  # (B, num_heads, T, T)
            # Extract last token attention for all heads in this layer: (B, num_heads, T)
            last_token_attn = weights[0, :, -1, :]  # (num_heads, T)

            # Sum over heads in this layer: (T,)
            layer_sum = last_token_attn.sum(dim=0)

            if summed_last_token_attn is None:
                summed_last_token_attn = layer_sum
            else:
                summed_last_token_attn = summed_last_token_attn + layer_sum

        # Divide by total number of heads to get average
        avg_last_token_attn = summed_last_token_attn / total_heads

        # Now compute segment scores directly from avg_last_token_attn
        T = avg_last_token_attn.shape[0]
        included_mask = build_included_mask(T, device=avg_last_token_attn.device)
        segment_scores = []

        for start, end in segment_ranges:
            score = sum_segment_attention(
                avg_last_token_attn, start, end, included_mask
            )
            segment_scores.append(score)

        if return_per_head:
            return segment_scores, per_head_scores
        else:
            return segment_scores

    else:
        # All heads mode: attns is list of tensors (L, B, H, T, T)
        print(f"[compute_segment_attention] Computing attention averaged over all {len(attns)} layers")

        all_layers = torch.stack(attns)

        # If return_per_head, compute per-head segment scores
        if return_per_head:
            # all_layers shape: (num_layers, B, num_heads, T, T)
            num_layers = all_layers.shape[0]
            num_heads = all_layers.shape[2]

            for layer_idx in range(num_layers):
                layer_attn = all_layers[layer_idx, 0, :, -1, :]  # (num_heads, T)
                T = layer_attn.shape[1]

                for head_idx in range(num_heads):
                    head_attn = layer_attn[head_idx]  # (T,)
                    included_mask = build_included_mask(T, device=head_attn.device)
                    head_segment_scores = []

                    for start, end in segment_ranges:
                        score = sum_segment_attention(
                            head_attn, start, end, included_mask
                        )
                        head_segment_scores.append(score)

                    per_head_scores[(layer_idx, head_idx)] = head_segment_scores

        # CORRECTED: Sum all heads with equal weight (1/total_heads for each head)
        # all_layers shape: (num_layers, B, num_heads, T, T)
        num_layers = all_layers.shape[0]
        num_heads = all_layers.shape[2]
        total_heads = num_layers * num_heads
        print(f"[compute_segment_attention] Total heads: {total_heads}")

        # Extract last token attention for all heads and sum them
        # all_layers[:, 0, :, -1, :] -> (num_layers, num_heads, T)
        last_token_all_heads = all_layers[:, 0, :, -1, :]  # (num_layers, num_heads, T)

        # Sum over layers and heads: (T,)
        summed_last_token_attn = last_token_all_heads.sum(dim=(0, 1))

        # Divide by total number of heads to get average
        avg_last_token_attn = summed_last_token_attn / total_heads

        # Compute segment scores
        T = avg_last_token_attn.shape[0]
        included_mask = build_included_mask(T, device=avg_last_token_attn.device)
        segment_scores = []

        for start, end in segment_ranges:
            score = sum_segment_attention(
                avg_last_token_attn, start, end, included_mask
            )
            segment_scores.append(score)

        if return_per_head:
            return segment_scores, per_head_scores
        else:
            return segment_scores


# ============================================================
# Test helper
# ============================================================

def test_attention_hook(model, tokenizer, prompt: str = "Hello"):
    hook = AttentionHook()
    hook.register_hooks(model)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

    hook.enable()
    with torch.no_grad():
        _ = model(input_ids)
    hook.disable()

    attns = hook.get_attention_weights()
    assert len(attns) > 0, "No attention captured"

    seg = compute_segment_attention_from_hooks(
        hook, [(0, input_ids.shape[1])]
    )

    hook.remove_hooks()
    return seg
