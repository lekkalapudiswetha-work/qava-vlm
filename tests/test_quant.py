import pytest
import torch

from qava.quant import QuantConfig, fake_quant, pack, quantize, storage_bytes, unpack


@pytest.mark.parametrize(
    ("bits", "codes", "byte"),
    [(2, [0, 1, 2, 3], 228), (4, [1, 2], 33)],
)
def test_exact_wire_format(bits, codes, byte):
    source = torch.tensor(codes, dtype=torch.uint8)
    encoded = pack(source, bits)
    assert encoded.dtype == torch.uint8
    assert encoded.tolist() == [byte]
    assert torch.equal(unpack(encoded, bits, len(codes)), source)


@pytest.mark.parametrize("bits", [2, 4])
def test_round_trip_of_padded_codes(bits):
    source = torch.arange(39, dtype=torch.uint8) % (1 << bits)
    encoded = pack(source, bits)
    assert encoded.numel() == (39 * bits + 7) // 8
    torch.testing.assert_close(unpack(encoded, bits, 39), source)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("constant", [0.0, -5.0, 5.0])
def test_constant_groups_including_nondivisible_axes(bits, symmetric, constant):
    source = torch.full((2, 19, 3), constant, dtype=torch.bfloat16)
    cfg = QuantConfig(bits, 7, symmetric, 1)
    packed = quantize(source, cfg)
    result = packed.dequantize()
    assert result.dtype == source.dtype
    torch.testing.assert_close(result, source)
    assert sum(packed.storage().values()) == storage_bytes(tuple(source.shape), cfg)


def test_asymmetric_affine_rounding_and_signed_codebook():
    source = torch.tensor([-1.0, 0.0, 1.0, 2.0])
    asymmetric = quantize(source, QuantConfig(2, 4))
    assert asymmetric.scale.tolist() == [[1.0]]
    assert asymmetric.zero_point.tolist() == [[1]]
    assert unpack(asymmetric.payload, 2, 4).tolist() == [0, 1, 2, 3]
    symmetric = quantize(source, QuantConfig(2, 4, True))
    assert symmetric.scale.tolist() == [[2.0]]
    assert unpack(symmetric.payload, 2, 4).max().item() <= 2


def test_int4_mean_error_and_ste_gradient():
    source = torch.randn(
        8, 29, generator=torch.Generator().manual_seed(123), requires_grad=True
    )
    low = fake_quant(source, QuantConfig(2, 16))
    high = fake_quant(source, QuantConfig(4, 16))
    torch.testing.assert_close(
        low.detach(), quantize(source, QuantConfig(2, 16)).dequantize()
    )
    assert not torch.equal(high.detach(), source)
    assert (high - source).square().mean() < (low - source).square().mean()
    low.sum().backward()
    assert torch.isfinite(source.grad).all() and (source.grad > 0).any()
    assert set(source.grad.unique().tolist()) <= {0, 1}
