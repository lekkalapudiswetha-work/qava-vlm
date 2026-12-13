# Training

The encoder adds one answer-letter token per prompt and masks question, options, visual placeholders, delimiters and padding with `-100`. The loss projects only the hidden positions that predict the answer tokens, which avoids materializing logits at ignored positions. PEFT trains the language `q_proj`, `k_proj`, `v_proj`, and `o_proj` adapters. The base and vision encoder are frozen by default. `train_vision: true` trains the vision encoder and saves its state separately. The dense, INT2, INT4 and calibrated-policy schemes are available. QAT requires a zero-length residual window.

Accelerate prepares the model, DDP workers, distributed loaders, scaler and optimizer. YAML controls rank, alpha, dropout, LR, warmup, epochs, batch size, accumulation, clipping, precision and gradient checkpointing.

## GPU environment

On a compatible CUDA host, install the locked dependencies and replace the PyTorch pair with the official wheel build matching the driver. For example, with CUDA 12.6 wheels:

```sh
uv sync --locked
uv pip install --torch-backend cu126 --reinstall-package torch --reinstall-package torchvision \
  'torch==2.8.0' 'torchvision==0.23.0'
. .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
qava calibrate --config configs/scienceqa.yaml --out runs/scienceqa-policy.json
qava train --config configs/scienceqa.yaml --scheme dense --out runs/scienceqa-dense
QAVA_WORKERS=2 scripts/launch_ddp.sh --config configs/scienceqa.yaml \
  --scheme policy --policy runs/scienceqa-policy.json --out runs/scienceqa-qat
qava benchmark --config configs/scienceqa.yaml --out runs/scienceqa-eval.json \
  --adapter ordinary=runs/scienceqa-dense/epoch-2 --adapter qat=runs/scienceqa-qat/epoch-2
```

Use the activated environment for those commands. An ordinary `uv run` can synchronize the project back to the CPU lock.

Append `--resume runs/scienceqa-qat/epoch-1` to a matching training command. Resume is at an epoch boundary and requires the same policy, training settings and world size. Accelerate persists optimizer, scheduler, scaler and per-rank RNG state. Checkpoints save adapters and policy, with vision state only when enabled.

For a two-process CPU smoke run, supply the tiny YAML config and a policy produced with that config. The launcher uses a single-node loopback rendezvous. Set `QAVA_PORT` to use a different local port.

The CPU pretrained pilot uses `configs/pretrained-lora-cpu.yaml` for both ordinary and quantization-aware LoRA, with rank 4, one epoch, four training examples and two validation examples.

For the larger checkpoint, `qava inspect --config configs/scienceqa-4b.yaml` reads only the pinned model configuration. It reports 36 language layers, 32 query heads, 8 KV heads, head dimension 128, and 147,456 dense BF16 bytes per cached token per sequence. The model card lists a checkpoint of approximately 8.9 GB in storage. The 4B config can be run with the same GPU commands. [Qwen3-VL-4B model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
