# Methodology

Calibration accumulates normalized squared reconstruction error and cosine similarity for INT2 and INT4 per layer, K/V side, KV head, and token region. Training and calibration use disjoint examples. Generated calibration data come from the model's own greedy continuation.

The allocator starts from INT2 and ranks feasible INT4 upgrades by marginal normalized error reduction per additional byte. Layer scope ties heads on the same side; head scope ties all regions. Modality scope handles regions independently and reserves a byte per reference prompt token. Random allocation uses the same byte costs and a seeded priority order. The budget includes scale and offset tensors, a dense residual, and policy metadata. It is calibrated for a target length and modality profile. The benchmark checks actual storage per example.

The error is a reconstruction proxy for task performance. Greedy allocation is approximate. The experiment gives visual tokens no fixed priority.

- [KIVI](https://arxiv.org/abs/2402.02750) studies asymmetric 2-bit compression with different key and value axes and a streaming residual. This reference uses feature-axis groups with K/V-specific configuration.
- [KVQuant](https://arxiv.org/abs/2401.18079) studies pre-RoPE keys, nonuniform codebooks, per-channel scaling, and outlier isolation. QAVA-VLM uses the post-RoPE cache boundary and uniform affine codebooks.
- [LoRA](https://arxiv.org/abs/2106.09685) provides the low-rank updates. This implementation applies fake quantization to K/V during adapter training.
- [Transformers cache guide](https://huggingface.co/docs/transformers/v4.57.6/en/kv_cache) documents the standard quantized-cache backends. QAVA-VLM implements its own packing and allocation.

These are distinctions in implementation. Research novelty and cross-paper performance require a matched comparison.
