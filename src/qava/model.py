"""Qwen3-VL integration for the pinned Transformers cache and attention APIs."""

import torch
from transformers import AutoConfig, Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_vl.modeling_qwen3_vl import eager_attention_forward

from .allocation import Layout, Policy
from .quant import QuantConfig, fake_quant

DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
QAT_BACKEND = "qava_eager"


def tiny_model(seed=42):
    """Random Qwen3-VL with real vision, mRoPE, DeepStack and GQA code paths."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        config = Qwen3VLConfig(
            image_token_id=124,
            video_token_id=125,
            vision_start_token_id=126,
            vision_end_token_id=127,
            text_config={
                "vocab_size": 128,
                "hidden_size": 128,
                "intermediate_size": 160,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "rope_scaling": {"rope_type": "default", "mrope_section": [4, 6, 6]},
                "pad_token_id": 0,
                "bos_token_id": 1,
                "eos_token_id": 2,
            },
            vision_config={
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_heads": 4,
                "patch_size": 4,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 128,
                "num_position_embeddings": 64,
                "deepstack_visual_indexes": [0],
            },
        )
        return Qwen3VLForConditionalGeneration._from_config(
            config, attn_implementation="eager"
        )


def load_model(config, device):
    if config.get("tiny", False):
        return tiny_model(config.get("seed", 42)).to(
            device, dtype=getattr(torch, config["dtype"])
        )
    return Qwen3VLForConditionalGeneration.from_pretrained(
        config.get("model", DEFAULT_MODEL),
        revision=config.get("model_revision"),
        dtype=getattr(torch, config["dtype"]),
        attn_implementation="eager",
        trust_remote_code=False,
    ).to(device)


def config_for(settings):
    if settings.get("tiny"):
        return tiny_model(settings["seed"]).config
    return AutoConfig.from_pretrained(
        settings["model"], revision=settings.get("model_revision")
    )


def layout_for(model) -> Layout:
    return layout_from_config(model.config, next(model.parameters()).dtype)


def layout_from_config(config, dtype) -> Layout:
    text = config.get_text_config()
    element_bytes = dtype.itemsize
    return Layout(
        text.num_hidden_layers,
        text.num_attention_heads,
        text.num_key_value_heads,
        text.head_dim,
        element_bytes,
    )


def simulate(states, widths, groups, symmetric, regions):
    heads = []
    for index, head in enumerate(states.unbind(dim=1)):
        choices = widths[index].tolist()
        if len(set(choices)) == 1:
            bits = choices[0]
            result = (
                fake_quant(head, QuantConfig(bits, groups, symmetric)) if bits else head
            )
        else:
            if regions is None:
                raise ValueError("Region-specific QAT requires token regions")
            result = head
            for bits in (2, 4):
                mask = torch.zeros_like(regions, dtype=torch.bool)
                for region, width in enumerate(choices):
                    if width == bits:
                        mask |= regions == region
                if bits in choices:
                    result = torch.where(
                        mask[..., None],
                        fake_quant(head, QuantConfig(bits, groups, symmetric)),
                        result,
                    )
        heads.append(result)
    return torch.stack(heads, dim=1)


def qat_attention(module, query, key, value, attention_mask, **kwargs):
    policy, groups, symmetric = module.qava_settings
    width = policy.widths[module.layer_idx]
    key = simulate(key, width[0], groups[0], symmetric[0], module.qava_regions)
    value = simulate(value, width[1], groups[1], symmetric[1], module.qava_regions)
    return eager_attention_forward(module, query, key, value, attention_mask, **kwargs)


def install_qat(model, policy: Policy, groups, symmetric):
    """Switch only language attention. Use use_cache=False during this phase."""
    ALL_ATTENTION_FUNCTIONS.register(QAT_BACKEND, qat_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(
        QAT_BACKEND, ALL_MASK_ATTENTION_FUNCTIONS["eager"]
    )
    language = model.model.language_model
    language.config._attn_implementation = QAT_BACKEND
    modules = [layer.self_attn for layer in language.layers]
    for module in modules:
        module.qava_settings = policy, groups, symmetric
        module.qava_regions = None
    return modules


def remove_qat(model):
    model.model.language_model.config._attn_implementation = "eager"
