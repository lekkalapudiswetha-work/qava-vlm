# Evaluation protocol

The public adapter pins the Parquet snapshot of [derek-thomas/ScienceQA](https://huggingface.co/datasets/derek-thomas/ScienceQA/tree/f18b0a70359ebfb41f658fd564208d0355b013f4). It samples only examples with images. A seed-shifted row index modulo 10 partitions the official training split. Bucket 0 is calibration and the other buckets are training. Validation and evaluation use the source validation and test splits. The mirror card labels its content CC BY-SA 4.0. The [original project](https://scienceqa.github.io/) specifies CC BY-NC-SA. Follow the original dataset terms when using the mirror. This repository distributes neither the dataset nor pretrained weights.

The task metric is first-token constrained option accuracy. The strongest logit among the offered option-letter token IDs wins. This protocol scores a selected visual subset. The measured latency uses unrestricted greedy decoding and a fixed token count for all methods. The separate synthetic task uses procedural images for pipeline testing.

A preprocessed sample is moved to the target device before measurement. Warmups precede recorded trials. Prefill is the initial forward pass. Time to first token includes greedy selection. Decode time averages subsequent tokens. CUDA synchronization surrounds timing boundaries. CUDA allocator peaks are null on CPU. The pre-trial allocated baseline includes model and input tensors.

Persistent cache storage counts live backing tensor storage, including packed padding and metadata. Shape descriptors and Python block bookkeeping are outside tensor-byte totals. Effective bit width is eight times persistent tensor bytes divided by the original cached K/V element count. Accuracy counts each example once regardless of the number of timing repeats.

Benchmark JSON includes trial rows, revisions, split IDs, configuration, allocation budgets, precision tables, calibration errors, and predictions. The plotting script builds CSV summaries, accuracy/memory/throughput figures, calibration and allocation heatmaps, reconstruction errors, context-length measurements, and training loss curves.

## External Transformers / Quanto comparator

Install the pinned comparison extra with `uv sync --locked --extra comparison`. Run with `--strategies dense quanto2 quanto4` to compare against Transformers 4.57.6 backed by Optimum Quanto 0.2.7. The comparator uses axis 0, the configured shared group size, and the upstream residual implementation. The evaluator counts the packed payload, scales, shifts and dense residual from the backend's tensor buffers.

The Transformers cache stores low-bit tensors at prefill but returns the original dense K/V for the prefill attention pass. QAVA-VLM uses the reconstructed packed K/V immediately. Consequently first-token constrained-choice accuracy is a dense-prefill control for Quanto. The autoregressive continuation and decode latency do exercise its compressed cache. Raw runs retain generated token IDs so the continuations can be compared separately.
