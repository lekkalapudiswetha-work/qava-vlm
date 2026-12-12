# Interview guide

| Topic | Points to cover |
|---|---|
| Cache memory | Start with K/V shapes and use KV heads for the byte formula. A 2B BF16 cache stores 112 KiB per token before compression. |
| Group size | Small groups track local activation changes at the cost of extra scales. A group larger than the head dimension pays padded payload cost. |
| Packing | Four INT2 or two INT4 codes fit in a byte. A scale and zero point reconstruct each group. Effective bits include padding and metadata. |
| Multimodal rotary | Qwen3-VL builds positions for text and vision upstream. The cache adapter acts after RoPE and keeps native masking and GQA. |
| Adaptive allocation | Calibrate error without held-out labels, then choose INT4 upgrades by error reduction per byte. Calibrate on a separate split. |
| QAT and LoRA | Fake quantization changes cache-bound K/V before attention. Detached statistics and a clipped STE carry gradients into low-rank projection adapters. |
| Benchmarks | Discuss persistent bytes, dequantized attention operands, allocator peaks and latency separately. Compare methods with the same inputs and decode lengths. |
| Kernel roadmap | A fused Triton or CUDA operator could unpack cache groups into attention tiles. First establish parity with the reference. |
