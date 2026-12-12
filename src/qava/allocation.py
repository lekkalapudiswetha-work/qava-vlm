"""Calibration and reproducible byte-budget allocation."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .quant import QuantConfig, quantize, storage_bytes

TEXT, VISUAL, GENERATED = range(3)


@dataclass
class Policy:
    widths: Tensor  # [layers, key/value, KV heads, text/visual/generated]

    def __post_init__(self):
        self.widths = (
            self.widths.to(device="cpu", dtype=torch.uint8).contiguous().clone()
        )
        if (
            self.widths.ndim != 4
            or self.widths.shape[1] != 2
            or self.widths.shape[-1] != 3
            or self.widths.numel() == 0
        ):
            raise ValueError("Expected widths shaped [layer, K/V, head, region]")
        if not set(self.widths.unique().tolist()) <= {0, 2, 4}:
            raise ValueError("Widths are 0 (native dtype), 2 or 4")

    @property
    def region_specific(self) -> bool:
        return bool((self.widths != self.widths[..., :1]).any())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.widths.tolist()) + "\n")

    @classmethod
    def load(cls, path: Path):
        return cls(torch.tensor(json.loads(path.read_text())))


def uniform(layers: int, heads: int, keys: int, values: int | None = None) -> Policy:
    widths = torch.full((layers, 2, heads, 3), keys, dtype=torch.uint8)
    widths[:, 1] = keys if values is None else values
    return Policy(widths)


@dataclass(frozen=True)
class Layout:
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    element_bytes: int

    def dense_bytes(self, batch: int, length: int) -> int:
        return (
            2
            * self.layers
            * batch
            * length
            * self.kv_heads
            * self.head_dim
            * self.element_bytes
        )


class Calibration:
    def __init__(self, group_sizes: tuple[int, int], symmetric: tuple[bool, bool]):
        self.groups = group_sizes
        self.symmetric = symmetric
        self.stats = defaultdict(lambda: torch.zeros(6, dtype=torch.float64))

    @torch.no_grad()
    def observe(
        self, layer: int, keys: Tensor, values: Tensor, regions: Tensor
    ) -> None:
        for side, states in enumerate((keys, values)):
            for head in range(states.shape[1]):
                for region in (TEXT, VISUAL, GENERATED):
                    source = states[:, head][regions == region]
                    if source.numel() == 0:
                        continue
                    self._measure((layer, side, head, region), source, side)

    def _measure(self, unit, source, side):
        original = source.float()
        stats = self.stats[unit]
        for idx, bits in enumerate((2, 4)):
            decoded = (
                quantize(
                    source, QuantConfig(bits, self.groups[side], self.symmetric[side])
                )
                .dequantize()
                .float()
            )
            stats[idx] += (original - decoded).square().sum().item()
            stats[3 + idx] += (
                torch.nn.functional.cosine_similarity(original, decoded, dim=-1)
                .sum()
                .item()
            )
        stats[2] += original.square().sum().item()
        stats[5] += original.shape[0]

    def errors(self, units) -> tuple[float, float]:
        values = [self.stats[key] for key in units if key in self.stats]
        if not values:
            return 0.0, 0.0
        total = torch.stack(values).sum(dim=0)
        denom = max(total[2].item(), 1e-12)
        return total[0].item() / denom, total[1].item() / denom

    def records(self):
        rows = []
        for unit, stats in sorted(self.stats.items()):
            layer, side, head, region = unit
            low, high = self.errors([unit])
            rows.append(
                {
                    "layer": layer,
                    "side": side,
                    "head": head,
                    "region": region,
                    "nmse2": low,
                    "nmse4": high,
                    "cosine2": (stats[3] / stats[5]).item(),
                    "cosine4": (stats[4] / stats[5]).item(),
                }
            )
        return rows


def allocate(
    layout: Layout,
    group_sizes: tuple[int, int],
    counts: tuple[int, int, int],
    budget: int,
    *,
    calibration: Calibration | None = None,
    strategy: str = "sensitivity",
    granularity: str = "head",
    residual: int = 0,
    seed: int = 42,
):
    """Greedy upgrades under a conservative, per-token-rounded byte budget.

    Counts describe target tokens evicted to low-bit storage, excluding the
    recent residual window. A token-sized payload accounts for byte padding
    even when packed runs later coalesce.
    """
    if budget < 0 or residual < 0 or min(counts) < 0:
        raise ValueError("Budget and token counts must be nonnegative")
    if strategy not in {"random", "sensitivity"} or granularity not in {
        "layer",
        "head",
        "modality",
    }:
        raise ValueError("Invalid allocation strategy or granularity")
    if strategy == "sensitivity" and calibration is None:
        raise ValueError("Sensitivity allocation requires calibration data")
    policy = uniform(layout.layers, layout.kv_heads, 2)
    grouped = defaultdict(list)
    for layer in range(layout.layers):
        for side in range(2):
            for head in range(layout.kv_heads):
                for region in range(3):
                    group = (layer, side)
                    if granularity != "layer":
                        group += (head,)
                    if granularity == "modality":
                        group += (region,)
                    grouped[group].append((layer, side, head, region))

    def cost(units, bits):
        return sum(
            counts[r]
            * storage_bytes((layout.head_dim,), QuantConfig(bits, group_sizes[s]))
            for _, s, _, r in units
        )

    fixed = layout.dense_bytes(1, residual) + policy.widths.untyped_storage().nbytes()
    base = fixed + sum(cost(units, 2) for units in grouped.values())
    max_cost = fixed + sum(cost(units, 4) for units in grouped.values())
    if base > budget:
        raise ValueError(
            f"Budget {budget} is below the INT2 floor of {base} bytes including metadata"
        )
    used = base
    rng = random.Random(seed)
    candidates = []
    for index, units in enumerate(grouped.values()):
        extra = cost(units, 4) - cost(units, 2)
        if extra == 0:
            continue
        if strategy == "random":
            score = rng.random()
        else:
            low, high = calibration.errors(units)
            score = (low - high) / extra
        candidates.append((-score, index, extra, units))
    for neg_score, _, extra, units in sorted(candidates):
        if neg_score < 0 and used + extra <= budget:
            used += extra
            for unit in units:
                policy.widths[unit] = 4
    return policy, {
        "budget_bytes": budget,
        "estimated_bytes": used,
        "int2_floor": base,
        "int4_ceiling": max_cost,
        "eligible_tokens": list(counts),
        "residual_tokens": residual,
    }
