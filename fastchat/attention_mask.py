"""Utility for masking attention heads during inference."""
import torch
from typing import List, Tuple, Optional


class AttentionHeadMasker:
    """
    Masks specific attention heads by directly modifying output projection weights.
    This is the most stable and efficient method for head masking.
    """

    def __init__(self, mask_heads: Optional[List[Tuple[int, int]]] = None):
        """
        Initialize the attention head masker.

        Args:
            mask_heads: List of (layer_idx, head_idx) tuples to mask.
                       Example: [(17, 19), (19, 15), (19, 17)]
        """
        self.mask_heads = mask_heads or []
        self.original_weights = {}  # Store original weights for restoration
        self.masked_layers = []  # Track which layers have been masked

    def register_hooks(self, model):
        """
        Apply masking by directly modifying output projection weights.
        This method is called 'register_hooks' for compatibility with the original API,
        but it actually modifies weights directly (no hooks involved).
        
        Args:
            model: The transformer model to mask
        """
        if not self.mask_heads:
            return

        # Group heads by layer for efficient processing
        layer_to_heads = {}
        for layer_idx, head_idx in self.mask_heads:
            if layer_idx not in layer_to_heads:
                layer_to_heads[layer_idx] = []
            layer_to_heads[layer_idx].append(head_idx)

        # Apply masking to each layer
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            # LLaMA/Qwen-style architecture
            self._mask_layers(model.model.layers, layer_to_heads, attn_attr='self_attn')
        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
            # GPT-style architecture
            self._mask_layers(model.transformer.h, layer_to_heads, attn_attr='attn')
        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'layers'):
            # Alternative transformer architecture
            self._mask_layers(model.transformer.layers, layer_to_heads, attn_attr='self_attn')
        else:
            print("Warning: Unrecognized model architecture. Masking may not work.")

    def _mask_layers(self, layers, layer_to_heads, attn_attr: str):
        """Mask attention heads for a list-like layer container."""
        for layer_idx, head_indices in layer_to_heads.items():
            try:
                layer = layers[layer_idx]
                if not hasattr(layer, attn_attr):
                    print(f"Warning: No {attn_attr} module found in layer {layer_idx}")
                    continue

                attn = getattr(layer, attn_attr)
                self._mask_attention_module(layer_idx, attn, head_indices)
            except (IndexError, TypeError, AttributeError) as e:
                print(f"✗ Could not mask layer {layer_idx}: {e}")

    def _mask_attention_module(self, layer_idx: int, attn, head_indices: List[int]):
        num_heads = self._get_num_heads(attn)
        head_dim = self._get_head_dim(attn, num_heads)

        if num_heads is None or head_dim is None:
            print(f"Warning: Could not determine head config for layer {layer_idx}")
            return

        proj_name, proj_weight = self._get_output_projection(attn)
        if proj_weight is None:
            print(f"Warning: No output projection found in layer {layer_idx}")
            return

        expected_width = num_heads * head_dim
        if proj_weight.shape[1] < expected_width:
            print(
                f"Warning: Output projection width {proj_weight.shape[1]} is smaller "
                f"than num_heads * head_dim ({expected_width}) for layer {layer_idx}"
            )
            return

        key = (layer_idx, proj_name)
        if key not in self.original_weights:
            self.original_weights[key] = proj_weight.data.clone()

        masked_heads = []
        with torch.no_grad():
            for head_idx in sorted(set(head_indices)):
                if 0 <= head_idx < num_heads:
                    start_idx = head_idx * head_dim
                    end_idx = start_idx + head_dim
                    proj_weight.data[:, start_idx:end_idx] = 0
                    masked_heads.append(head_idx)
                else:
                    print(
                        f"Warning: Head index {head_idx} out of range for layer {layer_idx} "
                        f"(num_heads={num_heads})"
                    )

        if masked_heads:
            self.masked_layers.append(layer_idx)
            print(
                f"✓ Layer {layer_idx}: Masked heads {masked_heads} "
                f"(num_heads={num_heads}, head_dim={head_dim}, proj={proj_name})"
            )

    def _get_output_projection(self, attn_module):
        if hasattr(attn_module, 'o_proj'):
            return 'o_proj', attn_module.o_proj.weight
        if hasattr(attn_module, 'c_proj'):
            return 'c_proj', attn_module.c_proj.weight
        return None, None

    def _get_num_heads(self, attn_module):
        for attr in ('num_heads', 'num_attention_heads', 'n_head'):
            value = getattr(attn_module, attr, None)
            if isinstance(value, int) and value > 0:
                return value

        config = getattr(attn_module, 'config', None)
        if config is not None:
            for attr in ('num_attention_heads', 'n_head'):
                value = getattr(config, attr, None)
                if isinstance(value, int) and value > 0:
                    return value

        q_proj = getattr(attn_module, 'q_proj', None)
        head_dim = getattr(attn_module, 'head_dim', None)
        if q_proj is not None and isinstance(head_dim, int) and head_dim > 0:
            return q_proj.weight.shape[0] // head_dim

        return None

    def _get_head_dim(self, attn_module, num_heads: Optional[int]):
        head_dim = getattr(attn_module, 'head_dim', None)
        if isinstance(head_dim, int) and head_dim > 0:
            return head_dim

        if isinstance(num_heads, int) and num_heads > 0:
            q_proj = getattr(attn_module, 'q_proj', None)
            if q_proj is not None:
                return q_proj.weight.shape[0] // num_heads

            _, proj_weight = self._get_output_projection(attn_module)
            if proj_weight is not None:
                return proj_weight.shape[1] // num_heads

        return None

    def remove_hooks(self):
        """Restore original weights (API compatible)"""
        self.restore_weights()

    def restore_weights(self):
        """Restore original weights before masking"""
        print(f"Note: To restore weights, call restore_weights_from_model(model)")

    def restore_weights_from_model(self, model):
        """Restore original weights from saved copies"""
        if not self.original_weights:
            print("No weights to restore")
            return

        restored_count = 0

        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            # LLaMA-style
            for (layer_idx, param_name), original_weight in self.original_weights.items():
                try:
                    layer = model.model.layers[layer_idx]
                    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, param_name):
                        with torch.no_grad():
                            getattr(layer.self_attn, param_name).weight.data.copy_(original_weight)
                        restored_count += 1
                        print(f"✓ Restored layer {layer_idx} {param_name} weights")
                except (IndexError, AttributeError):
                    pass

        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
            # GPT-style
            for (layer_idx, param_name), original_weight in self.original_weights.items():
                try:
                    layer = model.transformer.h[layer_idx]
                    if hasattr(layer, 'attn') and hasattr(layer.attn, param_name):
                        with torch.no_grad():
                            getattr(layer.attn, param_name).weight.data.copy_(original_weight)
                        restored_count += 1
                        print(f"✓ Restored layer {layer_idx} {param_name} weights")
                except (IndexError, AttributeError):
                    pass

        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'layers'):
            # Alternative transformer style
            for (layer_idx, param_name), original_weight in self.original_weights.items():
                try:
                    layer = model.transformer.layers[layer_idx]
                    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, param_name):
                        with torch.no_grad():
                            getattr(layer.self_attn, param_name).weight.data.copy_(original_weight)
                        restored_count += 1
                        print(f"✓ Restored layer {layer_idx} {param_name} weights")
                except (IndexError, AttributeError):
                    pass

        self.original_weights = {}
        self.masked_layers = []
        print(f"Restored {restored_count} layer(s)")

    @staticmethod
    def parse_mask_heads(mask_heads_str: Optional[str]) -> Optional[List[Tuple[int, int]]]:
        """
        Parse mask_heads string into list of tuples.
        Format: "layer,head;layer,head;..."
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
                print(f"Warning: Invalid mask_heads format: {pair}")

        return mask_heads if mask_heads else None


# For backward compatibility and testing
if __name__ == "__main__":
    print("AttentionHeadMasker - Weight Modification Method")
    print("\nUsage example:")
    print("""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from attention_mask import AttentionHeadMasker

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

mask_heads_str = "17,19;19,15;19,17;19,22;21,5"
mask_heads = AttentionHeadMasker.parse_mask_heads(mask_heads_str)
masker = AttentionHeadMasker(mask_heads)
masker.register_hooks(model)

messages = [{"role": "user", "content": "Hello!"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

masker.restore_weights_from_model(model)
""")
