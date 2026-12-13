# Pretrained Qwen3-VL-2B CPU follow-up

This pilot uses the pinned BF16 Qwen3-VL-2B checkpoint, image-bearing ScienceQA examples and CPU execution. The ordinary and QAT adapters each trained for one epoch from the same frozen base. They used the same four training examples, two validation examples, rank 4, and 1,605,632 trainable parameters. Both checkpoints are evaluated with the adaptive policy calibrated on two disjoint training examples.

| Training mode | Mean training cross-entropy | Validation cross-entropy |
|---|---:|---:|
| Ordinary LoRA | 0.584 | 1.422 |
| QAT LoRA | 15.613 | 10.666 |

The losses are from each training mode's own forward path. The held-out comparison runs both checkpoints through the same packed cache.

[Ordinary training log](training/pretrained-ordinary-cpu.json) · [QAT training log](training/pretrained-qat-cpu.json)

## Reproduce

```sh
uv sync --locked --extra comparison
. .venv/bin/activate
qava calibrate --config configs/pretrained-lora-cpu.yaml --out runs/pretrained-policy.json
qava train --config configs/pretrained-lora-cpu.yaml --scheme dense --out runs/pretrained-dense
qava train --config configs/pretrained-lora-cpu.yaml --scheme policy \
  --policy runs/pretrained-policy.json --out runs/pretrained-qat
qava benchmark --config configs/pretrained-comparison-cpu.yaml \
  --out runs/pretrained-followup.json --strategies dense adaptive quanto2 quanto4 \
  --adapter ordinary_lora=runs/pretrained-dense/epoch-1 \
  --adapter qat_lora=runs/pretrained-qat/epoch-1
```

The 4B configuration was inspected without loading weights. Full 4B inference, CUDA measurements and multi-GPU training remain pending.

## Held-out comparison

Every method ran the same four image-bearing examples, three generated tokens, one strategy warmup and one timing trial per example. All four expected options were B. Calibration, training, validation and test example IDs are disjoint.

| Method | First-token correct | Mean persistent cache (KiB) | Median CPU decode (ms/token) | Post-prefill tokens matching dense |
|---|---:|---:|---:|---:|
| Dense BF16 | 3/4 | 9,604.0 | 175.6 | 8/8 |
| QAVA adaptive, no adapter | 1/4 | 2,179.9 | 235.8 | 1/8 |
| Transformers Quanto INT2 | 3/4 | 1,500.6 | 275.6 | 2/8 |
| Transformers Quanto INT4 | 3/4 | 2,701.1 | 191.9 | 7/8 |
| Ordinary LoRA + QAVA adaptive | 0/4 | 2,179.9 | 160.0 | 0/8 |
| QAT LoRA + QAVA adaptive | 0/4 | 2,179.9 | 121.2 | 1/8 |

Both adapters produced the same four option predictions under the matched cache policy. This small pilot showed no QAT gain. Quanto prefill attends to the original dense K/V, making its first-token score a dense-prefill control. The later greedy tokens exercise compressed history. Token agreement counts positions on each method's own continuation and measures divergence rather than answer quality. CPU timings describe this one run.

[Raw trials and token IDs](pretrained-followup-cpu.json) · [Summary CSV](pretrained-followup-figures/summary.csv) · [Trade-off plot](pretrained-followup-figures/accuracy-storage-throughput.png)
