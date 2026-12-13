import pytest
import torch
from transformers.cache_utils import DynamicCache

from qava.data import Encoder, samples
from qava.experiment import decode
from qava.model import tiny_model
from qava.quanto import make_quanto, quanto_storage


@pytest.mark.parametrize("bits", [2, 4])
def test_external_quanto_preserves_prefill_and_packs_two_step_cache(bits):
    pytest.importorskip("optimum.quanto")
    cfg = {"tiny": True}
    model = tiny_model().eval()
    encoder = Encoder(cfg)
    prompt = encoder.prompt(next(samples(cfg, "test", 1)))
    dense_logits, _, _ = decode(model, prompt, DynamicCache(), 2)
    cache = make_quanto(model.config, bits, 32, 0)
    logits, output, _ = decode(model, prompt, cache, 2)

    torch.testing.assert_close(logits, dense_logits)
    assert output.shape == (1, 2)
    assert cache.get_seq_length() == prompt["input_ids"].shape[1] + 1
    size = quanto_storage(cache)
    elements_per_token = 2 * 2 * 2 * 32
    assert (
        size["payload"] == prompt["input_ids"].shape[1] * elements_per_token * bits // 8
    )
    assert size["residual"] == elements_per_token * torch.float32.itemsize
    assert size["scale"] and size["shift"]
