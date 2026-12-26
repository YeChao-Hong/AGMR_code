#!/usr/bin/env python3
"""Compare capture and output-delta masking with native eager attention.

The reference supplies a per-head, per-query additive mask directly to native
attention. It does not reconstruct Q/K/V or use the output-delta implementation.
"""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config

from .attention import SelectedHeadCapture, SelectedHeadMultiEdgeBias


def validate(model_type):
    torch.manual_seed(20261109)
    config_cls = LlamaConfig if model_type == "llama" else Qwen2Config
    config = config_cls(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval()
    ids = torch.randint(0, 128, (1, 24))
    heads = ((0, 1), (1, 2))
    first_query = 17
    keys = [3, 4, 5, 6]
    with torch.inference_mode():
        with SelectedHeadCapture(model, first_query, heads) as capture:
            base = model(ids, use_cache=False, output_attentions=True)
        capture_error = max(
            float(
                (
                    capture.weights[(layer, head)]
                    - base.attentions[layer][0, head, first_query, : first_query + 1]
                )
                .abs()
                .max()
            )
            for layer, head in heads
        )
        with SelectedHeadMultiEdgeBias(
            model, [(keys, float("-inf")), ([8, 9], 1.38629436)], first_query, heads
        ):
            delta = model(ids, use_cache=False).logits

        handles = []
        for layer, head in heads:

            def reference_hook(module, args, kwargs, head=head):
                hidden = kwargs["hidden_states"]
                n = hidden.shape[1]
                supplied = kwargs.get("attention_mask")
                if supplied is None:
                    supplied = torch.zeros((1, 1, n, n), dtype=hidden.dtype)
                    future = torch.arange(n)[None, :] > torch.arange(n)[:, None]
                    supplied.masked_fill_(future, float("-inf"))
                mask = supplied[:, :, :n, :n].expand(1, 4, n, n).clone()
                mask[:, head, first_query:, keys] = float("-inf")
                mask[:, head, first_query:, [8, 9]] += 1.38629436
                return args, {**kwargs, "attention_mask": mask}

            handles.append(
                model.model.layers[layer].self_attn.register_forward_pre_hook(
                    reference_hook, with_kwargs=True
                )
            )
        try:
            reference = model(ids, use_cache=False).logits
        finally:
            for handle in handles:
                handle.remove()
    mask_error = float((delta - reference).abs().max())
    prefix_error = float((delta[:, :first_query] - base.logits[:, :first_query]).abs().max())
    intervention_effect = float((delta - base.logits).abs().max())
    assert capture_error < 1e-6, capture_error
    assert mask_error < 1e-6, mask_error
    assert prefix_error == 0, prefix_error
    assert intervention_effect > 1e-6, intervention_effect
    return dict(
        model_type=model_type,
        capture_max_abs_error=capture_error,
        mask_native_reference_max_abs_error=mask_error,
        unaffected_prefix_max_abs_error=prefix_error,
        intervention_max_abs_logit_change=intervention_effect,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=("llama", "qwen2"), required=True)
    print(json.dumps(validate(parser.parse_args().model_type), indent=2))
