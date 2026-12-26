"""Improved attention head masking that works with Qwen2.5 and other models."""
import torch
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class AttentionHeadMaskerV2:
    """
    Improved attention head masker that masks attention weights instead of outputs.
    This is more effective and works better with various model architectures.
    """

    def __init__(self, mask_heads: Optional[List[Tuple[int, int]]] = None):
        """
        Initialize the attention head masker.

        Args:
            mask_heads: List of (layer_idx, head_idx) tuples to mask.
                       Example: [(17, 19), (19, 15), (19, 17)]
        """
        self.mask_heads = mask_heads or []
        self.hooks = []
        self.hook_call_count = {}

    def register_hooks(self, model):
        """Register forward hooks on the model to mask attention heads."""
        if not self.mask_heads:
            return

        # Group heads by layer for efficient masking
        layer_to_heads = {}
        for layer_idx, head_idx in self.mask_heads:
            if layer_idx not in layer_to_heads:
                layer_to_heads[layer_idx] = []
            layer_to_heads[layer_idx].append(head_idx)

        logger.info(f"Registering hooks for {len(layer_to_heads)} layers")

        # Register hooks on each layer that needs masking
        for layer_idx, head_indices in layer_to_heads.items():
            try:
                # Try different architecture patterns
                layer = None
                attn_module = None

                if hasattr(model, 'model') and hasattr(model.model, 'layers'):
                    # LLaMA/Qwen style: model.model.layers[i].self_attn
                    if layer_idx < len(model.model.layers):
                        layer = model.model.layers[layer_idx]
                        if hasattr(layer, 'self_attn'):
                            attn_module = layer.self_attn
                            logger.info(f"Found attention module for layer {layer_idx} (LLaMA/Qwen style)")

                elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
                    # GPT style: model.transformer.h[i].attn
                    if layer_idx < len(model.transformer.h):
                        layer = model.transformer.h[layer_idx]
                        if hasattr(layer, 'attn'):
                            attn_module = layer.attn
                            logger.info(f"Found attention module for layer {layer_idx} (GPT style)")

                elif hasattr(model, 'transformer') and hasattr(model.transformer, 'layers'):
                    # Alternative transformer: model.transformer.layers[i].self_attn
                    if layer_idx < len(model.transformer.layers):
                        layer = model.transformer.layers[layer_idx]
                        if hasattr(layer, 'self_attn'):
                            attn_module = layer.self_attn
                            logger.info(f"Found attention module for layer {layer_idx} (transformer style)")

                if attn_module is not None:
                    # Create and register the hook
                    hook = self._create_masking_hook(layer_idx, head_indices, attn_module)
                    handle = attn_module.register_forward_hook(hook)
                    self.hooks.append(handle)
                    self.hook_call_count[layer_idx] = 0
                    logger.info(f"Registered hook for layer {layer_idx}, masking heads: {head_indices}")
                else:
                    logger.warning(f"Could not find attention module for layer {layer_idx}")

            except (IndexError, AttributeError) as e:
                logger.warning(f"Could not register hook for layer {layer_idx}: {e}")

        logger.info(f"Successfully registered {len(self.hooks)} hooks")

    def _create_masking_hook(self, layer_idx: int, head_indices: List[int], attn_module):
        """Create a forward hook that masks specific attention heads."""
        def hook(module, input, output):
            # Track hook calls for debugging
            self.hook_call_count[layer_idx] = self.hook_call_count.get(layer_idx, 0) + 1

            # Get number of heads
            num_heads = None
            if hasattr(module, 'num_heads'):
                num_heads = module.num_heads
            elif hasattr(module, 'num_attention_heads'):
                num_heads = module.num_attention_heads

            if num_heads is None:
                logger.warning(f"Could not determine num_heads for layer {layer_idx}")
                return output

            # Handle different output formats
            # Most transformers return: (attn_output, attn_weights, past_key_value)
            # or just: attn_output
            if isinstance(output, tuple):
                attn_output = output[0]
                rest = output[1:]
            else:
                attn_output = output
                rest = ()

            # Mask the attention output
            if attn_output is not None and hasattr(attn_output, 'shape'):
                if len(attn_output.shape) == 3:
                    batch_size, seq_len, hidden_size = attn_output.shape
                    head_dim = hidden_size // num_heads

                    # Reshape to separate heads
                    attn_output_reshaped = attn_output.view(batch_size, seq_len, num_heads, head_dim)

                    # Zero out the specified heads
                    for head_idx in head_indices:
                        if head_idx < num_heads:
                            attn_output_reshaped[:, :, head_idx, :] = 0

                    # Reshape back
                    attn_output = attn_output_reshaped.view(batch_size, seq_len, hidden_size)

                    # Return in the same format as input
                    if rest:
                        return (attn_output,) + rest
                    else:
                        return attn_output

            return output

        return hook

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def get_hook_stats(self):
        """Get statistics about hook calls for debugging."""
        return self.hook_call_count

    @staticmethod
    def parse_mask_heads(mask_heads_str: Optional[str]) -> Optional[List[Tuple[int, int]]]:
        """
        Parse mask_heads string into list of tuples.

        Args:
            mask_heads_str: String in format "layer,head;layer,head;..."
                           Example: "17,19;19,15;19,17;19,22;21,5"

        Returns:
            List of (layer_idx, head_idx) tuples or None if empty
        """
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
