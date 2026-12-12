# Architecture

Transformers 4.57.6 projects Q, K and V, applies Q/K RMSNorm and the model's multimodal rotary embeddings, updates the language cache, then performs grouped-query attention. The adapter receives tensors shaped `[batch, KV heads, time, head dimension]` before head expansion. Vision and DeepStack feature processing remain upstream. See the [pinned Qwen3-VL source](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) and [cache interface](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py).

| Module | Responsibility |
|---|---|
| `quant.py` | Group parameters, packed codes, reconstruction, and STE |
| `allocation.py` | Layout, calibration statistics, budget, and precision policy |
| `cache.py` | Append-only packed layer, residual, reconstruction, and tensor accounting |
| `model.py` | Qwen3-VL loader and text-only QAT attention backend |
| `data.py` | Synthetic images, ScienceQA, multimodal processor, and label masking |
| `training.py` | PEFT adapters, Accelerate, sampler, and checkpoints |
| `experiment.py`, `cli.py` | Calibration, fixed-token decode, timing, and reports |

For each K/V head, a layer keeps a list of packed runs and an optional dense tail. Appending evicts old tokens from the tail into new blocks. The mask interface exposes the past length plus the query length and zero offset. Greedy evaluation provides image inputs only during prefill and delegates position calculations to the upstream model.

Model placeholder IDs identify image and video tokens after processor expansion. The prompt length separates generated positions. Text covers other prompt IDs, including delimiters. QAT registers a language-only attention backend and reuses the eager causal mask with the inference cache disabled.
