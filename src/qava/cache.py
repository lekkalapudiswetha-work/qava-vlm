"""Append-only Hugging Face cache layers with packed K/V and a dense tail."""

from collections import Counter
from itertools import groupby

import torch
from torch import Tensor
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicLayer

from .allocation import GENERATED, TEXT, Calibration, Policy
from .quant import Packed, QuantConfig, quantize


def token_regions(ids: Tensor, config, generated_from: int | None = None) -> Tensor:
    """Classify processor-expanded image/video placeholders and generated positions."""
    regions = torch.full_like(ids, TEXT)
    for token_id in (config.image_token_id, config.video_token_id):
        regions.masked_fill_(ids == token_id, 1)
    if generated_from is not None:
        regions[:, generated_from:] = GENERATED
    return regions


def regions_at(prompt: Tensor, start: int, size: int) -> Tensor:
    regions = prompt[:, start : start + size]
    if regions.shape[1] < size:
        regions = torch.nn.functional.pad(
            regions, (0, size - regions.shape[1]), value=GENERATED
        )
    return regions


class PackedLayer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, widths, groups, symmetric, residual, prompt):
        super().__init__()
        self.widths = widths
        self.groups = groups
        self.symmetric = symmetric
        self.residual = residual
        self.prompt = prompt
        self.length = 0
        self.tail: list[Tensor | None] = [None, None]
        self.tail_regions: list[int] = []
        self.blocks: list[list[list[Tensor | Packed]]] = [
            [[] for _ in range(widths.shape[1])] for _ in range(2)
        ]

    def lazy_initialization(self, key_states: Tensor):
        self.is_initialized = True
        self.device = key_states.device
        self.dtype = key_states.dtype

    def get_mask_sizes(self, cache_position):
        return self.length + cache_position.shape[0], 0

    def get_seq_length(self):
        return self.length

    def get_max_cache_shape(self):
        return -1

    def reset(self):
        self.length = 0
        self.is_initialized = False
        self.tail = [None, None]
        self.tail_regions = []
        self.blocks = [[[] for _ in heads] for heads in self.blocks]

    def reorder_cache(self, beam_idx):
        raise NotImplementedError(
            "PackedLayer supports greedy or sampled single-sequence inference"
        )

    @torch.no_grad()
    def update(self, key_states, value_states, cache_kwargs=None):
        if (
            key_states.shape != value_states.shape
            or key_states.shape[1] != self.widths.shape[1]
        ):
            raise ValueError(
                "K/V must share the configured [batch, KV head, time, dim] shape"
            )
        size = key_states.shape[-2]
        if key_states.shape[0] != 1:
            raise ValueError("The reference packed cache supports batch size one")
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        regions = (
            self.tail_regions + regions_at(self.prompt, self.length, size)[0].tolist()
        )
        split = max(len(regions) - self.residual, 0)
        for side, fresh in enumerate((key_states, value_states)):
            previous = self.tail[side]
            combined = (
                fresh if previous is None else torch.cat((previous, fresh), dim=-2)
            )
            for head, blocks in enumerate(self.blocks[side]):
                bits = [int(self.widths[side, head, r]) for r in regions[:split]]
                offset = 0
                for width, group in groupby(bits):
                    end = offset + sum(1 for _ in group)
                    vectors = combined[:, head, offset:end, :]
                    if width:
                        blocks.append(
                            quantize(
                                vectors,
                                QuantConfig(
                                    width, self.groups[side], self.symmetric[side]
                                ),
                            )
                        )
                    else:
                        blocks.append(
                            vectors.clone(memory_format=torch.contiguous_format)
                        )
                    offset = end
            self.tail[side] = (
                combined[..., split:, :].clone() if split < len(regions) else None
            )
        self.tail_regions = regions[split:]
        self.length += size
        return self.materialize(0), self.materialize(1)

    def materialize(self, side):
        heads = []
        for index, blocks in enumerate(self.blocks[side]):
            pieces = [b.dequantize() if isinstance(b, Packed) else b for b in blocks]
            if self.tail[side] is not None:
                pieces.append(self.tail[side][:, index])
            heads.append(torch.cat(pieces, dim=-2))
        return torch.stack(heads, dim=1)

    def storage(self):
        sizes = Counter()
        for blocks in self.blocks:
            for head in blocks:
                for block in head:
                    if isinstance(block, Packed):
                        sizes.update(block.storage())
                    else:
                        sizes["dense"] += block.untyped_storage().nbytes()
        for tail in self.tail:
            if tail is not None:
                sizes["residual"] += tail.untyped_storage().nbytes()
        return sizes


class PackedCache(Cache):
    def __init__(
        self, policy: Policy, groups, symmetric, residual: int, prompt: Tensor
    ):
        if residual < 0 or prompt.ndim != 2 or prompt.shape[0] != 1:
            raise ValueError(
                "Expected batch-one prompt regions and a nonnegative residual"
            )
        # Uniform policies do not need to retain any per-position metadata.
        self.prompt = (
            prompt.to(device="cpu", dtype=torch.uint8).contiguous().clone()
            if policy.region_specific
            else torch.zeros((1, 0), dtype=torch.uint8)
        )
        self.policy = policy
        super().__init__(
            layers=[
                PackedLayer(widths, groups, symmetric, residual, self.prompt)
                for widths in policy.widths
            ]
        )

    def storage(self):
        sizes = Counter(
            allocation=self.policy.widths.untyped_storage().nbytes(),
            modality=self.prompt.untyped_storage().nbytes(),
        )
        for layer in self.layers:
            sizes.update(layer.storage())
        return dict(sizes)


class ObserverLayer(DynamicLayer):
    def __init__(self, calibration, layer, prompt):
        super().__init__()
        self.calibration = calibration
        self.layer = layer
        self.prompt = prompt

    def update(self, key_states, value_states, cache_kwargs=None):
        regions = regions_at(self.prompt, self.get_seq_length(), key_states.shape[-2])
        self.calibration.observe(self.layer, key_states, value_states, regions)
        return super().update(key_states, value_states, cache_kwargs)


def observer_cache(layers: int, calibration: Calibration, prompt: Tensor) -> Cache:
    return Cache(
        layers=[ObserverLayer(calibration, index, prompt) for index in range(layers)]
    )


def dense_storage(cache: Cache) -> int:
    return sum(
        tensor.untyped_storage().nbytes()
        for layer in cache.layers
        for tensor in (layer.keys, layer.values)
        if tensor is not None
    )
