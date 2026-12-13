# Limitations

- The packed-cache reference supports batch-one append-only greedy decoding. Beam reorder, speculative decoding, offloading, and compiled or static caches are outside the implementation.
- Per-head packing runs in eager PyTorch. Each layer reconstructs floating-point K/V for attention on every step. Persistent storage savings can coexist with slower decode and higher transient memory.
- Byte budgets apply to a configured token and modality profile. Raw trials show actual budget satisfaction. Host object overhead and allocator fragmentation are outside persistent tensor-byte counts.
- Calibration is static. Reconstruction is a proxy, and greedy allocation is approximate. Small CPU samples cannot establish a population accuracy effect.
- QAT uses detached statistics and supervised option-token cross-entropy. Distillation and attention-output reconstruction are planned. QAT with a nonzero recent-token window remains unimplemented.
- Larger pretrained variants, CUDA allocator results, and multi-GPU fine-tuning remain pending. The Quanto CPU pilot uses dense prefill. HQQ remains untested.
- The public adapter covers image-bearing ScienceQA examples. TextVQA, ChartQA, MMMU and MMBench remain future work.
