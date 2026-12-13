# Measured results

## Pretrained Qwen3-VL-2B on ScienceQA

An Apple silicon CPU ran the pinned checkpoint in BF16 and used the pinned ScienceQA Parquet revision. Calibration used two image-bearing training examples. Evaluation used the first four qualifying image-bearing test examples, with two timing trials plus a strategy warmup. Each trial generated three tokens and cached 61–121 positions by the final step. All four targets happened to be option B, so the sample is too small and imbalanced to estimate general accuracy.

| Strategy | Correct | Mean cache (KiB) | Effective bits | Compression | Median tokens/s |
|---|---:|---:|---:|---:|---:|
| Dense BF16 | 3/4 | 9,604 | 16.00 | 1.00× | 0.37 |
| Uniform INT4 | 0/4 | 2,777 | 4.63 | 3.46× | 0.55 |
| Uniform INT2 | 0/4 | 1,577 | 2.63 | 6.09× | 0.91 |
| Random INT2/INT4 | 0/4 | 2,180 | 3.63 | 4.41× | 0.89 |
| Sensitivity-aware INT2/INT4 | 1/4 | 2,180 | 3.63 | 4.41× | 0.60 |

The mixed strategies used an identical 5,000,000-byte target budget, including metadata. The estimated allocation used 4,996,416 bytes at the reference context of 192 tokens. Actual contexts were shorter, and each strategy met the target on every timed example. A separate one-example BF16 diagnostic produced identical prefill logits, greedy first token, and first-layer K/V under native caching and the adapter's dense mode. The INT2/INT4 diagnostic logits were finite. Timings are descriptive CPU observations from a single host; GPU latency and allocator effects remain open.

[Raw trials](pretrained-cpu.json) · [CSV](pretrained-figures/summary.csv) · [Trade-off plot](pretrained-figures/accuracy-storage-throughput.png) · [Calibration](pretrained-figures/sensitivity-and-error.png) · [Allocation](pretrained-figures/precision-policy.png)

## Synthetic tiny-model smoke

The random-weight model used actual Qwen3-VL vision, GQA, mRoPE and cache APIs. On eight held-out synthetic color-choice images, the untrained model got 0/8 across the measured cache policies. Both ordinary and QAT LoRA got 8/8 using the same adaptive inference policy. This establishes end-to-end trainability on the synthetic task. It provides no evidence of a QAT advantage. At 67 cached positions, dense FP32 occupied 67.00 KiB, uniform INT4 11.02 KiB, uniform INT2 6.83 KiB, head-wise mixed 8.92 KiB, and modality-aware mixed 8.78 KiB.

Single-process QAT validation loss changed from 3.340 to 2.923 across two epochs. Ordinary LoRA changed from 3.239 to 2.847. A separate two-process CPU `torchrun` QAT run completed both epochs and saved adapter checkpoints. Its effective batch size differed from the single-process run.

Executed tiny ablations cover group sizes 32, 64, and 128; symmetric and asymmetric quantization; K-only and V-only compression; layer, head, and modality allocation; two budgets; two context lengths; a four-token residual; and the ordinary versus QAT LoRA pipelines. [Ablation raw trials](ablations) · [Tiny raw trials](tiny-cpu.json) · [Context/storage figure](tiny-figures/memory-context.png) · [Training loss](tiny-figures/training-loss.png) · [CPU DDP record](training/tiny-qat-ddp.json)

The [pretrained CPU follow-up](pretrained-cpu-followup.md) compares 2B ordinary and QAT LoRA plus the Quanto baseline. Full-scale GPU ScienceQA, CUDA peaks, multi-GPU training and larger-checkpoint inference remain pending.
