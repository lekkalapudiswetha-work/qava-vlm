import pytest
import torch

from qava.allocation import (
    GENERATED,
    TEXT,
    VISUAL,
    Calibration,
    Layout,
    Policy,
    allocate,
    uniform,
)
from qava.cache import PackedCache, token_regions
from qava.model import tiny_model


def test_budget_includes_group_metadata_allocation_residual_and_seed(tmp_path):
    layout = Layout(1, 8, 2, 32, 4)
    counts = (6, 2, 1)
    params = (layout, (32, 32), counts)
    with pytest.raises(ValueError, match="INT2 floor"):
        allocate(*params, 100, strategy="random", residual=2)
    one, report = allocate(*params, 1700, strategy="random", residual=2, seed=3)
    two, _ = allocate(*params, 1700, strategy="random", residual=2, seed=3)
    assert report["int2_floor"] == 1504
    assert report["estimated_bytes"] <= 1700
    assert torch.equal(one.widths, two.widths)
    one.save(tmp_path / "policy.json")
    assert torch.equal(one.widths, Policy.load(tmp_path / "policy.json").widths)


def test_sensitivity_upgrade_favors_higher_margin():
    layout = Layout(1, 4, 2, 32, 4)
    cal = Calibration((32, 32), (False, False))
    for side in range(2):
        for h in range(2):
            cal.stats[0, side, h, 0][:3] = torch.tensor(
                [1 + 3 * (h == 1 and side == 0), 0.2, 5]
            )
    policy, _ = allocate(layout, (32, 32), (1, 0, 0), 72, calibration=cal)
    assert policy.widths[0, 0, 1].tolist() == [4, 4, 4]
    assert (policy.widths[:, 1] == 2).all()


def test_incremental_residual_storage_and_causal_mask_extent():
    policy = uniform(1, 2, 2)
    cache = PackedCache(
        policy, (32, 32), (False, False), 2, torch.zeros((1, 3), dtype=torch.long)
    )
    first = torch.randn(1, 2, 3, 32)
    later = torch.randn(1, 2, 2, 32)
    kv = cache.update(first, first * 0.75, 0)
    assert cache.get_mask_sizes(torch.arange(3, 5), 0) == (5, 0)
    last_k, last_v = cache.update(later, later * 0.75, 0)
    torch.testing.assert_close(last_k[..., -2:, :], later)
    torch.testing.assert_close(last_v[..., -2:, :], later * 0.75)
    torch.testing.assert_close(kv[0][:, :, :1], last_k[:, :, :1])
    assert cache.get_seq_length() == 5
    assert cache.layers[0].keys is None and cache.layers[0].values is None
    assert cache.storage() == {
        "allocation": 12,
        "modality": 0,
        "payload": 96,
        "scale": 48,
        "zero_point": 12,
        "residual": 1024,
    }
    cache.reset()
    assert cache.get_seq_length() == 0


def test_modality_bits_and_generated_tokens_are_distinct():
    config = tiny_model().config
    ids = torch.tensor([[7, config.image_token_id, config.video_token_id, 12]])
    regions = token_regions(ids, config, 3)
    assert regions.tolist() == [[TEXT, VISUAL, VISUAL, GENERATED]]
    policy = uniform(1, 1, 2)
    policy.widths[..., VISUAL] = 4
    cache = PackedCache(policy, (32, 32), (False, False), 0, regions[:, :3])
    data = torch.randn(1, 1, 4, 32)
    cache.update(data, data, 0)
    assert cache.storage()["payload"] == 96
    assert cache.storage()["modality"] == 3
