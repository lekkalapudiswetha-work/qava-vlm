# QAVA-VLM

**Quantization-Aware Adaptive KV-Cache Compression for Vision-Language Models**

QAVA-VLM is a PyTorch research reference for compressing the key/value cache of Qwen3-VL. It packs INT2 and INT4 codes, allocates precision from calibrated reconstruction error under a byte budget, and uses the same quantizer for LoRA fine-tuning. The default checkpoint is [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).

Vision-language prompts can contain hundreds of visual tokens. Dense cache memory grows with visual, textual, and generated positions. The byte count is

```text
2 × layers × batch × cached tokens × KV heads × head dimension × bytes per element
```

Qwen3-VL-2B has 28 language layers, 16 query heads, 8 KV heads, and head dimension 128. A BF16 cache costs 114,688 bytes per cached token per sequence. Measurements include packed payloads, padding, scales, zero points, allocation metadata, modality tags, and recent dense states. Reconstructed attention tensors contribute to transient memory.

```mermaid
flowchart LR
    I["Qwen3-VL processor"] --> M["Qwen3-VL vision and language stack"]
    M --> K["Post-mRoPE keys and projected values"]
    K --> C["Calibration by layer, head and modality"]
    C --> P["Byte-budgeted INT2 and INT4 policy"]
    K --> R["Packed cache plus recent dense tokens"]
    P --> R
    R --> D["Dequantize into native attention dtype"]
    D --> A["Grouped-query causal attention"]
    P --> Q["Fake quantization and LoRA training"]
    K --> Q
    Q --> A
```

- **Quantization.** The general group-wise quantizer supports a configurable axis. Cache groups run along the head dimension. Affine quantization uses FP32 scales and uint8 zero points. Symmetric codebooks use signed levels from −1 to 1 for INT2 and −7 to 7 for INT4.
- **Packing.** Four INT2 codes or two INT4 codes occupy one byte. The first code goes in the least significant lane.
- **Allocation.** The calibrator ranks INT4 upgrades by normalized reconstruction error reduction per additional byte. Scope can be a layer, KV head, K/V side, or processor-derived text, visual, or generated region.
- **Inference.** A Transformers cache layer receives post-rotary keys and projected values before GQA head expansion. It appends packed blocks and can keep a dense recent-token window. Attention computation remains floating point.
- **Training.** Fake quantization uses a clipped straight-through estimator and detached statistics at the same boundary with `use_cache=False`. PEFT applies LoRA to the language attention projections.

## CPU quick start

Install [uv](https://docs.astral.sh/uv/) and use Python 3.11 or 3.12. The tiny model uses actual Qwen3-VL architecture and vision preprocessing with random weights.

```sh
uv sync --locked
uv run pytest -q
uv run qava calibrate --config configs/cpu.yaml --out runs/tiny-policy.json
uv run qava train --config configs/cpu.yaml --scheme dense --out runs/dense
uv run qava train --config configs/cpu.yaml --scheme policy --policy runs/tiny-policy.json --out runs/qat
uv run qava benchmark --config configs/cpu.yaml --out runs/tiny.json \
  --strategies dense int4 int2 random adaptive modality \
  --adapter ordinary=runs/dense/epoch-2 --adapter qat=runs/qat/epoch-2
uv run python scripts/generate_plots.py runs/tiny.json --out runs/plots
```

The pretrained CPU configuration downloads the pinned 2B weights and ScienceQA shards to the Hugging Face cache. See the [GPU and DDP instructions](docs/training.md).

```sh
uv run qava benchmark --config configs/pretrained-cpu.yaml --out runs/pretrained.json
uv run python scripts/run_ablations.py --config configs/cpu.yaml \
  --grid configs/cpu-ablations.yaml --out runs/ablations
```

## Research progress

| Work | Status |
|---|---|
| INT2/INT4 packing, cache accounting, GQA, multimodal processing and causal parity | Implemented and tested |
| Native Qwen3-VL cache integration | Tested on the tiny model and exercised with pretrained 2B inference |
| Random, sensitivity-aware, layer/head and modality-aware precision | Measured in tiny-model experiments |
| Ordinary and QAT LoRA, adapter checkpoints and resume | Tested in tiny supervised training |
| Two-process CPU DDP with Accelerate and torchrun | Completed on the tiny model |
| Pretrained ordinary versus QAT LoRA and Quanto INT2/INT4 | Measured in a four-example CPU pilot |
| 4B checkpoint | Configuration verified, inference pending |
| CUDA peak memory and multi-GPU scaling | Blocked by hardware |
| Fused low-bit kernels, dynamic precision, distillation, more datasets | Planned |

See [measured results](results/README.md), the [pretrained CPU follow-up](results/pretrained-cpu-followup.md), the [evaluation protocol](docs/evaluation.md), and [limitations](docs/limitations.md). [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Quantization mathematics](docs/quantization-mathematics.md) · [Training](docs/training.md) · [Interview guide](docs/interview-guide.md) · [MIT license](LICENSE)
