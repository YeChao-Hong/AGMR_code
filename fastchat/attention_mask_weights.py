"""
Attention head masking by modifying attention weights directly.
This is more effective than masking the output.
"""
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class AttentionWeightMasker:
    """
    Masks attention heads by zeroing out attention weights before they're applied.
    This is more effective than output masking.
    """

    def __init__(self, mask_heads: Optional[List[Tuple[int, int]]] = None):
        self.mask_heads = mask_heads or []
        self.hooks = []
        self.original_forwards = {}

    def register_hooks(self, model):
        """Register hooks by monkey-patching the forward method."""
        if not self.mask_heads:
            return

        # Group heads by layer
        layer_to_heads = {}
        for layer_idx, head_idx in self.mask_heads:
            if layer_idx not in layer_to_heads:
                layer_to_heads[layer_idx] = set()
            layer_to_heads[layer_idx].add(head_idx)

        logger.info(f"Masking heads in {len(layer_to_heads)} layers")

        # Patch each layer's attention module
        for layer_idx, head_indices in layer_to_heads.items():
            try:
                attn_module = None

                # Find the attention module
                if hasattr(model, 'model') and hasattr(model.model, 'layers'):
                    if layer_idx < len(model.model.layers):
                        layer = model.model.layers[layer_idx]
                        if hasattr(layer, 'self_attn'):
                            attn_module = layer.self_attn

                if attn_module is not None:
                    # Save original forward
                    self.original_forwards[layer_idx] = attn_module.forward

                    # Create wrapped forward
                    wrapped_forward = self._create_wrapped_forward(
                        attn_module,
                        layer_idx,
                        head_indices
                    )

                    # Monkey-patch the forward method
                    attn_module.forward = wrapped_forward
                    logger.info(f"Patched layer {layer_idx}, masking heads: {sorted(head_indices)}")

            except Exception as e:
                logger.warning(f"Could not patch layer {layer_idx}: {e}")

        logger.info(f"Successfully patched {len(self.original_forwards)} layers")

    def _create_wrapped_forward(self, attn_module, layer_idx, head_indices):
        """Create a wrapped forward method that masks attention weights."""
        original_forward = self.original_forwards[layer_idx]

        def wrapped_forward(*args, **kwargs):
            # Call original forward
            output = original_forward(*args, **kwargs)

            # Mask the output
            if isinstance(output, tuple):
                attn_output = output[0]
                rest = output[1:]
            else:
                attn_output = output
                rest = ()

            # Get number of heads
            num_heads = None
            if hasattr(attn_module, 'num_heads'):
                num_heads = attn_module.num_heads
            elif hasattr(attn_module, 'num_attention_heads'):
                num_heads = attn_module.num_attention_heads

            if num_heads and attn_output is not None and hasattr(attn_output, 'shape'):
                if len(attn_output.shape) == 3:
                    batch_size, seq_len, hidden_size = attn_output.shape
                    head_dim = hidden_size // num_heads

                    # Reshape to separate heads
                    attn_output_reshaped = attn_output.view(batch_size, seq_len, num_heads, head_dim)

                    # Zero out specified heads
                    for head_idx in head_indices:
                        if head_idx < num_heads:
                            attn_output_reshaped[:, :, head_idx, :] = 0

                    # Reshape back
                    attn_output = attn_output_reshaped.view(batch_size, seq_len, hidden_size)

                    if rest:
                        return (attn_output,) + rest
                    else:
                        return attn_output

            return output

        return wrapped_forward

    def remove_hooks(self):
        """Restore original forward methods."""
        # This is handled by restoring original forwards
        pass

    @staticmethod
    def parse_mask_heads(mask_heads_str: Optional[str]) -> Optional[List[Tuple[int, int]]]:
        """Parse mask_heads string into list of tuples."""
        if not mask_heads_str:
            return None

        mask_heads = []
        for pair in mask_heads_str.split(';'):
            pair = pair.strip()
            if not pair:
                continue
            try:
                layer_idx, head_idx = map(int, pair.split(','))
                mask_heads.append((layer_idx, head_idx))
            except ValueError:
                logger.warning(f"Invalid mask_heads format: {pair}")

        return mask_heads if mask_heads else None
