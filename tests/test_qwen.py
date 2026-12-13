import json

import torch
from transformers.cache_utils import DynamicCache

from qava.allocation import uniform
from qava.cache import PackedCache, token_regions
from qava.cli import summarize
from qava.data import Encoder, samples
from qava.experiment import decode, evaluate
from qava.model import install_qat, layout_for, tiny_model
from qava.training import apply_lora, forward_loss, train

CFG = {"tiny": True, "seed": 42, "device": "cpu", "dtype": "float32"}


def test_real_qwen_native_dense_generation_parity_and_gqa():
    model = tiny_model().eval()
    layout = layout_for(model)
    inputs = Encoder(CFG).prompt(next(samples(CFG, "test", 1)))
    assert layout.query_heads == 4 and layout.kv_heads == 2
    regions = token_regions(inputs["input_ids"], model.config)
    assert (regions == 1).sum() == inputs["image_grid_thw"][0].prod() // 4
    native = DynamicCache()
    reference = PackedCache(
        uniform(layout.layers, layout.kv_heads, 0), (32, 32), (False, False), 2, regions
    )
    logits, tokens, _ = decode(model, inputs, native, 3)
    actual, out, _ = decode(model, inputs, reference, 3)
    torch.testing.assert_close(actual, logits)
    torch.testing.assert_close(out, tokens, rtol=0, atol=0)
    torch.testing.assert_close(
        reference.layers[0].materialize(0), native.layers[0].keys
    )
    expected = layout.dense_bytes(1, native.get_seq_length())
    assert expected == sum(reference.storage().values()) - 24
    assert native.layers[0].values.shape == (1, 2, 66, 32)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            attention_mask=torch.ones_like(inputs["input_ids"]),
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
    assert torch.equal(generated[:, -3:], tokens)


def test_attention_is_causal_with_a_shared_multimodal_prefix():
    model = tiny_model().eval()
    inputs = Encoder(CFG).prompt(next(samples(CFG, "test", 1)))
    prefix = inputs.pop("input_ids")
    with torch.no_grad():
        left = model(
            input_ids=torch.cat((prefix, prefix.new_tensor([[20]])), dim=-1),
            use_cache=False,
            **inputs,
        )
        right = model(
            input_ids=torch.cat((prefix, prefix.new_tensor([[41]])), dim=-1),
            use_cache=False,
            **inputs,
        )
    torch.testing.assert_close(left.logits[:, :-1], right.logits[:, :-1])


def test_qat_changes_forward_and_reaches_lora_kv_weights():
    base = tiny_model()
    model = apply_lora(base, {"rank": 4})
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("language_model" in n and "lora_" in n for n in trainable)
    batch = Encoder(CFG).training_batch(list(samples(CFG, "train", 2)))
    assert (batch["labels"] != -100).sum() == 2
    native = forward_loss(model, batch, base, [])
    inputs = {k: v for k, v in batch.items() if k != "boundaries"}
    torch.testing.assert_close(native, model(use_cache=False, **inputs).loss)
    modules = install_qat(base, uniform(2, 2, 2), (32, 32), (False, False))
    compressed = forward_loss(model, batch, base, modules)
    assert not torch.isclose(native, compressed)
    compressed.backward()
    for projection in (".k_proj.", ".v_proj."):
        gradients = [
            p.grad for n, p in trainable.items() if projection in n and ".lora_B." in n
        ]
        assert gradients and any(
            g.abs().sum() > 0 and torch.isfinite(g).all() for g in gradients
        )


def test_smoke_training_resume_and_adapter_only(tmp_path):
    config = {
        **CFG,
        "train_examples": 4,
        "validation_examples": 2,
        "batch_size": 2,
        "epochs": 2,
        "gradient_checkpointing": True,
    }
    policy = uniform(2, 2, 4)
    history = train(config, tmp_path / "initial", policy)
    checkpoint = tmp_path / "initial" / "epoch-1"
    assert (checkpoint / "adapter" / "adapter_model.safetensors").is_file()
    assert not (checkpoint / "model.safetensors").exists()
    assert history[0]["max_gradient_norm"] > 0
    after = train(config, tmp_path / "resumed", policy, str(checkpoint))
    assert history == after
    data = json.loads((tmp_path / "resumed" / "training.json").read_text())
    assert data["qat"] and len(data["history"]) == 2


def test_evaluation_metrics_include_metadata_and_avoid_repeat_inflation():
    model = tiny_model().eval()
    record = evaluate(
        model,
        {**CFG, "eval_examples": 2, "warmups": 0, "new_tokens": 2, "repeats": 2},
        Encoder(CFG),
        torch.device("cpu"),
        uniform(2, 2, 2),
    )
    row = record["trials"][0]
    assert row["cache_bytes"] == sum(row["storage"].values())
    assert row["metadata_bytes"] > 0 and row["compression_ratio"] > 1
    results = summarize({"experiments": {"int2": record}})
    assert results[0]["examples"] == 2 and results[0]["trials"] == 4
