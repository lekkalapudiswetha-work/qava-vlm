"""Supervised LoRA with Accelerate, resumable epoch boundaries, and QAT."""

import json
import os
from functools import partial
from math import ceil
from pathlib import Path

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from peft import LoraConfig, get_peft_model
from peft.utils import load_peft_weights, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from .allocation import Policy
from .cache import GENERATED, token_regions
from .data import Encoder, samples
from .experiment import quant_settings, to_device
from .model import install_qat, load_model


def apply_lora(base, config):
    # Restrict matching to language attention, since the vision model uses its
    # own attention implementation and can optionally train separately.
    model = get_peft_model(
        base,
        LoraConfig(
            r=config.get("rank", 8),
            lora_alpha=config.get("alpha", 16),
            lora_dropout=config.get("dropout", 0.0),
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
            bias="none",
        ),
    )
    if config.get("train_vision", False):
        base.model.visual.requires_grad_(True)
    return model


def batch_regions(batch, config):
    regions = token_regions(batch["input_ids"], config)
    positions = torch.arange(regions.shape[1], device=regions.device)
    return regions.masked_fill(
        positions[None] >= batch["boundaries"][:, None], GENERATED
    )


def forward_loss(model, batch, base, modules):
    if modules:
        regions = batch_regions(batch, base.config)
        for module in modules:
            module.qava_regions = regions
    inputs = {k: v for k, v in batch.items() if k not in {"boundaries", "labels"}}
    # Qwen shifts labels by one token. Only the preceding prompt positions
    # contribute to the option-token objective, so project those positions.
    boundaries = batch["boundaries"]
    rows = torch.arange(boundaries.numel(), device=boundaries.device)
    positions, indices = torch.unique(boundaries - 1, sorted=True, return_inverse=True)
    output = model(use_cache=False, logits_to_keep=positions, **inputs)
    scores = output.logits[rows, indices].float()
    return torch.nn.functional.cross_entropy(scores, batch["labels"][rows, boundaries])


def train(
    config, output: Path, policy: Policy | None = None, resume: str | None = None
):
    if policy is not None and config.get("residual", 0):
        raise ValueError("Teacher-forced QAT currently requires residual=0")
    accelerator = Accelerator(
        cpu=config.get("device") == "cpu",
        mixed_precision=config.get("mixed_precision", "no"),
        gradient_accumulation_steps=config.get("accumulation", 1),
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=True, data_seed=config["seed"]
        ),
    )
    set_seed(config["seed"])
    base = load_model(config, accelerator.device)
    adapters = apply_lora(base, config)
    modules = (
        install_qat(base, policy, *quant_settings(config)) if policy is not None else []
    )
    if config.get("gradient_checkpointing", False):
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    encoder = Encoder(config)
    training = list(samples(config, "train", config.get("train_examples", 16)))
    validating = list(
        samples(config, "validation", config.get("validation_examples", 4))
    )
    if not training or not validating:
        raise ValueError("Training and validation require qualifying examples")
    batch_size = config.get("batch_size", 2)
    collate = partial(Encoder.training_batch, encoder)
    loader = DataLoader(
        training, batch_size=batch_size, shuffle=True, collate_fn=collate
    )
    validation = DataLoader(validating, batch_size=batch_size, collate_fn=collate)

    parameters = [
        parameter for parameter in adapters.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(parameters, lr=config.get("learning_rate", 0.001))
    model, optimizer, loader, validation = accelerator.prepare(
        adapters, optimizer, loader, validation
    )
    updates = ceil(len(loader) / accelerator.gradient_accumulation_steps)
    epochs = config.get("epochs", 2)
    if epochs < 1:
        raise ValueError("Train for at least one epoch")
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        config.get("warmup", 0),
        epochs * updates,
    )
    accelerator.register_for_checkpointing(scheduler)

    def save_hook(models, weights, directory):
        weights.clear()
        if accelerator.is_main_process:
            output_dir = Path(directory)
            accelerator.unwrap_model(models[0]).save_pretrained(output_dir / "adapter")
            if config.get("train_vision", False):
                save_file(
                    {
                        k: v.detach().cpu().contiguous()
                        for k, v in base.model.visual.state_dict().items()
                    },
                    output_dir / "vision.safetensors",
                )
            if policy is not None:
                policy.save(output_dir / "policy.json")

    def load_hook(models, directory):
        wrapped = accelerator.unwrap_model(models.pop())
        checkpoint = Path(directory)
        old_policy = checkpoint / "policy.json"
        if old_policy.exists() != (policy is not None) or (
            policy is not None
            and not torch.equal(Policy.load(old_policy).widths, policy.widths)
        ):
            raise ValueError(
                "Resume checkpoint uses a different fake-quantization policy"
            )
        result = load_peft_weights(
            str(checkpoint / "adapter"), device=str(accelerator.device)
        )
        set_peft_model_state_dict(wrapped, result)
        if config.get("train_vision", False):
            base.model.visual.load_state_dict(
                load_file(checkpoint / "vision.safetensors")
            )

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)
    history = []
    start_epoch = 0
    if resume:
        directory = Path(resume)
        previous = json.loads((directory / "progress.json").read_text())
        for key, value in previous["config"].items():
            if key != "device" and config.get(key) != value:
                raise ValueError(f"Resume configuration changed: {key}")
        if previous["world_size"] != accelerator.num_processes:
            raise ValueError("Resume requires the original number of workers")
        accelerator.load_state(directory)
        history = previous["history"]
        start_epoch = len(history)

    for epoch in range(start_epoch, epochs):
        model.train()
        loader.set_epoch(epoch)
        loss_sum, batches = 0.0, 0
        grad_max = 0.0
        for batch in loader:
            batch = to_device(batch, accelerator.device)
            with accelerator.accumulate(model):
                loss = forward_loss(model, batch, base, modules)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    norm = accelerator.clip_grad_norm_(
                        parameters, config.get("gradient_clip", 1.0)
                    )
                    grad_max = max(grad_max, float(norm))
                optimizer.step()
                if accelerator.sync_gradients and not optimizer.step_was_skipped:
                    scheduler.step()
                optimizer.zero_grad()
            loss_sum += float(accelerator.gather(loss.detach().reshape(1)).mean())
            batches += 1
        model.eval()
        losses = []
        with torch.no_grad():
            for batch in validation:
                batch = to_device(batch, accelerator.device)
                loss = forward_loss(model, batch, base, modules)
                losses.extend(
                    accelerator.gather_for_metrics(
                        loss.repeat(batch["labels"].shape[0])
                    ).tolist()
                )
        entry = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / batches,
            "validation_loss": sum(losses) / len(losses),
            "max_gradient_norm": grad_max,
        }
        history.append(entry)
        directory = output / f"epoch-{epoch + 1}"
        accelerator.save_state(directory)
        if accelerator.is_main_process:
            record = {
                "config": config,
                "history": history,
                "world_size": accelerator.num_processes,
                "trainable_parameters": sum(p.numel() for p in parameters),
                "qat": policy is not None,
                "train_ids": [v.id for v in training],
                "validation_ids": [v.id for v in validating],
            }
            (directory / "progress.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            (output / "training.json").write_text(json.dumps(record, indent=2) + "\n")
            accelerator.print(json.dumps(entry))
        accelerator.wait_for_everyone()
    accelerator.end_training()
    return history


def distributed_world() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))
