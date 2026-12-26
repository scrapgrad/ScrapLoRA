# Study 7 — ScrapLoRA V5 on Qwen3-4B

**Can we keep V4's tool-calling accuracy while lowering its training memory peak on an 8 GB Mac?** In one matched run, splitting the frozen layers into two stages and recomputing activations brought peak MLX allocation down from **3.43 GB to 1.78 GB**. This cost 28 minutes of additional training time and 1.82 GB of extra disk space. Both variants scored 78/85 on the additional examples. V5 made one more error on the separate synthetic set.

[Aggregate measurements and paired counts](scraplora-qwen3-study-7.json) · [Prior Qwen3-4B comparison](README.md#study-6--qwen3-4b-on-an-8-gb-apple-m2)

## Where the memory went

| Resource | V4 | V5 |
|---|---:|---:|
| Peak MLX allocation during frozen-layer precomputation | 2.99 GB | 1.59 GB |
| Peak MLX allocation during adapter fitting | 3.43 GB | 1.78 GB |
| Cached activations on disk | 1.14 GB | 2.96 GB |
| Precomputation | 27 min 56 s | 28 min 46 s |
| Adapter fitting | 1 h 23 min 35 s | 1 h 50 min 56 s |
| Recorded total | 1 h 51 min 31 s | 2 h 19 min 41 s |

The overall peak fell **48.2%** and recorded time rose **25.3%**. GB is decimal. The peak is the maximum MLX allocation across the preparation and fitting processes. It excludes evaluation, the operating system and other applications. The 1.78 GB figure is not a minimum device memory specification.

The input embedding and blocks 0–15 produced intermediate hidden states. A second process read those states from disk and ran blocks 16–30. We stored the shared 1,318-token prompt prefix once at each boundary. All 6,652 final per-example cached tensors and the shared prefix matched V4 byte for byte. Both disk caches were retained for this measurement. File sizes do not measure physical SSD traffic.

During training, only blocks 31–35, the final normalization and the shared embedding/output weights were needed. V5 checkpointed the first four of those five blocks, recomputing intermediate values during backpropagation. It also set the MLX memory guideline to 1.55 GB. That setting is not a hard cap. The split cache, recomputation and allocator changes were tested together, so the comparison cannot isolate their individual effects.

## Pilot and full run

In a 512-example pilot, partial recomputation peaked at 1.74 GB and took 644 seconds including preparation. Recomputing one block at a time peaked at 1.64 GB and took 749 seconds. Both produced identical adapter files at all three epoch boundaries. We took the faster configuration under 2 GB into the full run.

Both full runs used the same [4-bit base checkpoint](https://huggingface.co/mlx-community/Qwen3-4B-4bit/tree/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25), Apple M2 with 8 GB of unified memory, MLX 0.31.2, mlx-lm 0.31.3 and seed 42. The adapter ranks were 12, 10, 8, 6 and 4 in ascending block order on Q, K, V and O projections. Both trained 819,200 parameters with scale 2, no dropout, AdamW at 0.0001, no weight decay and gradient norm clipping at 1. The 6,652 / 4,989 / 3,326 examples per pass followed identical orders, for 1,872 updates in groups of up to eight. Only target positions entered the language-model loss.

| Evaluation | V4 | V5 | Correct only in V4 | Correct only in V5 |
|---|---:|---:|---:|---:|
| Validation for checkpoint selection | 42/44 | 42/44 | 0 | 0 |
| Additional historical examples | 78/85 | 78/85 | 2 | 2 |
| Separate synthetic examples | 47/52 | 46/52 | 1 | 0 |

Greedy decoding was limited to 64 tokens with thinking disabled. A tool call counted only if the name and all arguments matched. A decision had to match its label. We selected epoch 2 in both runs by maximizing validation exact matches, then minimizing unnecessary calls and finally target-token negative log likelihood.

Each model scored 120/129 on the combined historical set, including the 44 validation items. This total is not an independent test. On the 85 additional items both models got 50/51 calls and 28/34 decisions right. They each made two unnecessary calls. V5 corrected two items and lost two others. On the synthetic set the extra error was a tool call on an out-of-scope request, taking unnecessary calls from two to three. That set contains 13 scenario families and has been used in previous comparisons.

## Energy and scope

We sampled the Mac's SystemLoad field approximately every five seconds, interpreting its values as milliwatts. Trapezoidal integration over 8,409 seconds gave **about 54.8 Wh for the whole machine**. There were 1,673 samples and 147 changes in the reported load. The interval includes process startup and cache checks. Evaluation is excluded. The recorded training durations above come from stage timers and exclude some bookkeeping. We have no matching full V4 power trace, so this study does not establish an energy reduction.

This is a single-seed result on a shared computer and a narrow tool-calling task. The identical historical totals do not demonstrate statistical equivalence. We are reporting aggregate results only. Inputs, predictions, adapter weights and optimizer states remain private.
