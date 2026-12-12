"""Group-wise affine quantization and genuine uint8 bit packing."""

from dataclasses import dataclass
from math import ceil, prod

import torch
from torch import Tensor


@dataclass(frozen=True)
class QuantConfig:
    bits: int = 4
    group_size: int = 32
    symmetric: bool = False
    axis: int = -1

    def __post_init__(self):
        if self.bits not in (2, 4) or self.group_size < 1:
            raise ValueError("Use 2 or 4 bits and a positive group size")


def pack(codes: Tensor, bits: int) -> Tensor:
    if bits not in (2, 4):
        raise ValueError("Packing supports INT2 and INT4")
    width = 8 // bits
    flat = codes.flatten().to(torch.uint8)
    if flat.numel() % width:
        flat = torch.nn.functional.pad(flat, (0, -flat.numel() % width))
    lanes = flat.reshape(-1, width)
    shifts = torch.arange(0, 8, bits, device=flat.device, dtype=torch.uint8)
    return (lanes << shifts).sum(dim=1, dtype=torch.int32).to(torch.uint8)


def unpack(data: Tensor, bits: int, count: int) -> Tensor:
    if bits not in (2, 4) or not 0 <= count <= data.numel() * (8 // bits):
        raise ValueError("Invalid bit width or logical element count")
    shifts = torch.arange(0, 8, bits, device=data.device, dtype=torch.uint8)
    return ((data[:, None] >> shifts) & ((1 << bits) - 1)).flatten()[:count]


def group_parameters(x: Tensor, cfg: QuantConfig):
    moved = x.detach().movedim(cfg.axis, -1).float()
    prefix, n = moved.shape[:-1], moved.shape[-1]
    if not n:
        raise ValueError("Cannot quantize an empty axis")
    padded = torch.nn.functional.pad(moved, (0, -n % cfg.group_size))
    groups = padded.reshape(*prefix, ceil(n / cfg.group_size), cfg.group_size)
    if cfg.symmetric:
        radius = (1 << (cfg.bits - 1)) - 1
        scale = groups.abs().amax(-1, keepdim=True) / radius
        zp = torch.full_like(scale, radius, dtype=torch.uint8)
        max_code = 2 * radius  # Signed [-1, 1] or [-7, 7]; spare code is unused.
    else:
        max_code = (1 << cfg.bits) - 1
        low = groups.amin(-1, keepdim=True).clamp(max=0)
        high = groups.amax(-1, keepdim=True).clamp(min=0)
        scale = (high - low) / max_code
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        zp = (-low / safe).round().clamp(0, max_code).to(torch.uint8)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = (groups / scale).round().add(zp).clamp(0, max_code).to(torch.uint8)
    return codes, scale, zp


@dataclass(frozen=True)
class Packed:
    payload: Tensor
    scale: Tensor
    zero_point: Tensor
    config: QuantConfig
    shape: tuple[int, ...]
    dtype: torch.dtype

    def dequantize(self) -> Tensor:
        codes = unpack(
            self.payload, self.config.bits, self.scale.numel() * self.config.group_size
        )
        values = (
            codes.reshape(*self.scale.shape[:-1], self.config.group_size).float()
            - self.zero_point.float()
        ) * self.scale
        axis = self.config.axis % len(self.shape)
        return (
            values.flatten(-2)[..., : self.shape[axis]].movedim(-1, axis).to(self.dtype)
        )

    def storage(self) -> dict[str, int]:
        return {
            "payload": self.payload.untyped_storage().nbytes(),
            "scale": self.scale.untyped_storage().nbytes(),
            "zero_point": self.zero_point.untyped_storage().nbytes(),
        }


def quantize(x: Tensor, cfg: QuantConfig) -> Packed:
    if not x.is_floating_point():
        raise TypeError("Quantization expects floating-point input")
    codes, scale, zero = group_parameters(x, cfg)
    return Packed(pack(codes, cfg.bits), scale, zero, cfg, tuple(x.shape), x.dtype)


def fake_quant(x: Tensor, cfg: QuantConfig) -> Tensor:
    """Detached scales and identity STE inside the representable interval."""
    codes, scale, zero = group_parameters(x, cfg)
    radius = (1 << (cfg.bits - 1)) - 1
    max_code = 2 * radius if cfg.symmetric else (1 << cfg.bits) - 1
    length = x.shape[cfg.axis]
    decoded = ((codes.float() - zero.float()) * scale).flatten(-2)[..., :length]
    low = (-zero.float() * scale).expand_as(codes).flatten(-2)[..., :length]
    high = (
        ((max_code - zero.float()) * scale).expand_as(codes).flatten(-2)[..., :length]
    )
    moved = x.movedim(cfg.axis, -1)
    inside = ((moved.detach() >= low) & (moved.detach() <= high)).to(x.dtype)
    # Compute the zero-valued gradient carrier before adding the decoded tensor.
    return (decoded.to(x.dtype) + (moved - moved.detach()) * inside).movedim(
        -1, cfg.axis
    )


def storage_bytes(shape: tuple[int, ...], cfg: QuantConfig) -> int:
    axis = cfg.axis % len(shape)
    groups = prod(shape[:axis] + shape[axis + 1 :]) * ceil(shape[axis] / cfg.group_size)
    return ceil(groups * cfg.group_size * cfg.bits / 8) + 5 * groups
