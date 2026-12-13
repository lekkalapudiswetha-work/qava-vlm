"""Fixed-token inference, timing, calibration, and ablation metrics."""

from dataclasses import asdict
from time import perf_counter

import torch
from transformers.cache_utils import DynamicCache

from .allocation import Calibration, Policy, allocate, uniform
from .cache import PackedCache, dense_storage, observer_cache, token_regions
from .data import Encoder, samples
from .model import layout_for
from .quanto import make_quanto, quanto_storage


def quant_settings(config):
    common_group = config.get("group_size", 32)
    shared_symmetric = config.get("symmetric", False)
    return (
        (
            config.get("key_group_size", common_group),
            config.get("value_group_size", common_group),
        ),
        (
            config.get("key_symmetric", shared_symmetric),
            config.get("value_symmetric", shared_symmetric),
        ),
    )


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def decode(model, prompt, cache, tokens: int):
    if tokens < 1:
        raise ValueError("Generate at least one token")
    ids = prompt["input_ids"]
    device = ids.device
    mask = prompt.get("attention_mask", torch.ones_like(ids))
    position = torch.arange(ids.shape[1], device=device)
    vision = {
        k: v
        for k, v in prompt.items()
        if k not in {"input_ids", "attention_mask", "position_ids"}
    }
    sync(device)
    start = perf_counter()
    output = model(
        input_ids=ids,
        attention_mask=mask,
        past_key_values=cache,
        cache_position=position,
        use_cache=True,
        logits_to_keep=1,
        **vision,
    )
    sync(device)
    prefill = perf_counter() - start
    first_logits = output.logits[:, -1]
    token = first_logits.argmax(-1, keepdim=True)
    sync(device)
    first = perf_counter() - start
    generated = [token]
    position = position[-1:] + 1
    decode_times = []
    for _ in range(tokens - 1):
        passage = perf_counter()
        mask = torch.cat((mask, torch.ones_like(token)), dim=1)
        output = model(
            input_ids=token,
            attention_mask=mask,
            past_key_values=cache,
            cache_position=position,
            use_cache=True,
            logits_to_keep=1,
        )
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        position += 1
        generated.append(token)
        sync(device)
        decode_times.append(perf_counter() - passage)
    seconds = perf_counter() - start
    return (
        first_logits,
        torch.cat(generated, dim=1),
        {
            "prefill_seconds": prefill,
            "ttft_seconds": first,
            "decode_seconds_per_token": sum(decode_times) / len(decode_times)
            if decode_times
            else None,
            "inference_seconds": seconds,
            "tokens_per_second": tokens / seconds,
        },
    )


def to_device(prompt, device):
    return {
        key: value.to(device)
        for key, value in prompt.items()
        if isinstance(value, torch.Tensor)
    }


def calibrate(model, config, encoder, device):
    groups, symmetric = quant_settings(config)
    calibration = Calibration(groups, symmetric)
    layout = layout_for(model)
    measurements = []
    for sample in samples(config, "calibration", config.get("calibration_examples", 4)):
        prompt = to_device(encoder.prompt(sample), device)
        regions = token_regions(prompt["input_ids"], model.config)
        cache = observer_cache(layout.layers, calibration, regions)
        _, _, _ = decode(model, prompt, cache, config.get("calibration_tokens", 3))
        measurements.append(sample.id)
    if not measurements:
        raise ValueError("Calibration split has no qualifying samples")
    return calibration, measurements


def make_policy(name, layout, config, calibration=None):
    if name in {"dense", "int2", "int4", "keys2", "values2"}:
        bits = {
            "dense": (0, 0),
            "int2": (2, 2),
            "int4": (4, 4),
            "keys2": (2, 0),
            "values2": (0, 2),
        }[name]
        return uniform(layout.layers, layout.kv_heads, *bits), {}
    if name not in {"adaptive", "random", "layer", "modality"}:
        raise ValueError(f"Unknown policy {name}")
    token_counts = tuple(config["target_token_counts"])
    residual = config.get("residual", 0)
    groups, _ = quant_settings(config)
    # Region-aware cache also retains a byte per prompt position.
    modality_bytes = (
        config.get("target_prompt_tokens", sum(token_counts[:2]) + residual)
        if name == "modality"
        else 0
    )
    policy, metrics = allocate(
        layout,
        groups,
        token_counts,
        config["budget_bytes"] - modality_bytes,
        calibration=calibration,
        strategy="random" if name == "random" else "sensitivity",
        granularity=name if name in {"layer", "modality"} else "head",
        seed=config["seed"],
        residual=residual,
    )
    for k in ("budget_bytes", "estimated_bytes", "int2_floor", "int4_ceiling"):
        metrics[k] += modality_bytes
    return policy, metrics


def evaluate(
    model,
    config,
    encoder: Encoder,
    device,
    policy: Policy | None,
    *,
    dense: bool = False,
    quanto_bits: int | None = None,
):
    if policy is None and quanto_bits is None:
        raise ValueError("QAVA and dense evaluations require a policy")
    groups, symmetric = quant_settings(config)
    layout = layout_for(model)
    data = list(samples(config, "test", config.get("eval_examples", 8)))
    if not data:
        raise ValueError("No eligible held-out examples")
    rows = []
    tokens = config.get("new_tokens", 4)
    repeats, warmups = config.get("repeats", 3), config.get("warmups", 1)
    if repeats < 1 or warmups < 0:
        raise ValueError("Use at least one timing repeat and nonnegative warmup")

    def trial(sample, trial_index):
        prompt = to_device(encoder.prompt(sample), device)
        regions = token_regions(prompt["input_ids"], model.config)
        if quanto_bits is not None:
            if groups[0] != groups[1] or any(symmetric):
                raise ValueError("Quanto comparison requires one asymmetric group size")
            cache = make_quanto(
                model.config, quanto_bits, groups[0], config.get("residual", 0)
            )
        elif dense:
            cache = DynamicCache()
        else:
            cache = PackedCache(
                policy, groups, symmetric, config.get("residual", 0), regions
            )
        if device.type == "cuda":
            sync(device)
            allocated = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        first, output, times = decode(model, prompt, cache, tokens)
        predicted = int(first[0, encoder.choices(sample)].argmax().item())
        if quanto_bits is not None:
            size = quanto_storage(cache)
        elif dense:
            size = {"dense": dense_storage(cache)}
        else:
            size = cache.storage()
        length = cache.get_seq_length()
        base = layout.dense_bytes(1, length)
        total = sum(size.values())
        return {
            "example": sample.id,
            "trial": trial_index,
            "prediction": predicted,
            "target": sample.answer,
            "correct": predicted == sample.answer,
            "prompt_tokens": prompt["input_ids"].shape[1],
            "visual_tokens": int((regions == 1).sum().item()),
            "cache_tokens": length,
            "generated_tokens": output.shape[1],
            "generated_ids": output[0].tolist(),
            "storage": size,
            "cache_bytes": total,
            "metadata_bytes": sum(
                size.get(k, 0)
                for k in ("scale", "zero_point", "shift", "allocation", "modality")
            ),
            "dense_theoretical_bytes": base,
            "compression_ratio": base / total,
            "effective_bits": 8 * total / (base / layout.element_bytes),
            "budget_satisfied_measured": total <= config["budget_bytes"]
            if "budget_bytes" in config
            else None,
            "gpu_model_and_input_baseline_allocated_bytes": allocated
            if device.type == "cuda"
            else None,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None,
            **times,
        }

    for index in range(warmups):
        trial(data[index % len(data)], -1)
    for sample in data:
        for index in range(repeats):
            rows.append(trial(sample, index))
    return {
        "layout": asdict(layout),
        "mode": "synthetic_random_weight" if config.get("tiny") else "scienceqa",
        "samples": len(data),
        "policy": None if quanto_bits is not None else policy.widths.tolist(),
        "quanto_bits": quanto_bits,
        "trials": rows,
    }
