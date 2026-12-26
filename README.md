# ScrapLoRA experiments on FunctionGemma and Qwen3-4B

**Latest study** · [ScrapLoRA V5 on Qwen3-4B](scraplora-qwen3-study-7.md) · [Aggregate metrics](scraplora-qwen3-study-7.json)

These experiments compare where LoRA adapters are placed and how that placement affects task accuracy and peak GPU memory. Studies 1–3 used the same FunctionGemma checkpoint and FP32. Studies 1 and 2 used an NVIDIA Tesla T4 and three epochs per run. Study 3 used Apple M2 with 8 GB of unified memory. [Study 4](#study-4--scraplora-on-functiongemma) compares routed ScrapLoRA with a historical MLX run on 6,652 training examples.

## Study 1 — ScrapLoRA v1

ScrapLoRA scored decoder blocks by their relative change in hidden states during a calibration pass. The five-block configuration selected blocks 10, 11, 13, 16, and 17, using zero-based indices. A same-budget control adapted the final five blocks. The LoRA reference adapted all 18 blocks at rank 8.

| Method | Exact matches out of 52, seeds 42 / 43 / 44 | Median peak allocated VRAM |
| --- | ---: | ---: |
| All-block LoRA | 29 / 36 / 35 | 5,620 MiB |
| ScrapLoRA, five selected blocks | 24 / 22 / 20 | 4,848 MiB |
| Final five blocks | 25 / 25 / 25 | 4,685 MiB |

ScrapLoRA reduced peak allocated VRAM by a paired median of **13.74%** and added a paired median of **14 errors**. It missed the targets of at least 20% less VRAM and at most five extra errors. The final-five control used less memory and scored higher than ScrapLoRA on all three seeds. The five-block configuration was carried forward for diagnosis after both candidate budgets fell short of the memory target on validation.

[Study 1 metrics, including validation and held-out test results](scraplora-results.json)

## Study 2 — Equal-parameter placement

Both configurations trained **204,800 adapter parameters**. The final-five configuration used rank 8 per active block. The distributed configuration used ranks 2 and 3 across all 18 blocks. Both trained on the same 332 examples and were evaluated on the same 52 validation examples. The original 52-example held-out test set was excluded from this study.

| Method | Exact matches out of 52, seeds 42 / 43 / 44 | Median validation token NLL | Median peak allocated VRAM |
| --- | ---: | ---: | ---: |
| Final five blocks | 25 / 21 / 18 | 0.230 | 4,685 MiB |
| Distributed across 18 blocks | 29 / 33 / 30 | 0.142 | 5,610 MiB |

The distributed configuration gained 4, 12, and 12 correct responses on the three paired seeds. Median exact tool calls rose from 15/35 to 25/35, while median correct decisions across the clarification and out-of-scope examples fell from 6/17 to 5/17. The gain cost **about 925 MiB (19.7%)** in additional peak allocated VRAM compared with the final-five configuration. Equal adapter parameter counts can therefore lead to different accuracy and training-memory costs. These runs leave the contribution of individual blocks unresolved.

[Study 2 metrics, including validation loss and error counts](scraplora-placement-results.json)

## Measurement for Studies 1 and 2

Peak VRAM refers to PyTorch's peak allocated GPU memory during model loading, any calibration, and training. Evaluation is outside that interval. Validation token NLL is the mean negative log-likelihood of supervised response tokens under teacher forcing. The model revision and per-seed measurements are recorded in the JSON files.

## Study 3 — Apple M2 training and response routing

We used 332 development examples for training and 52 for validation. The validation set contains 35 tool calls, four clarification requests and 13 out-of-scope requests. We reused it for model selection and comparison. The held-out test set stayed unused.

### One-epoch screening and layer probes

With seed 42, the original five-block layout scored 15/52. Mixing the token-average training loss with 10%, 25% or 40% mean first-token loss gave 14, 12 and 12 correct responses. Equal weighting per example gave 12. The 25% mixture reduced validation token NLL from 0.935 to 0.722 despite fewer exact matches.

We fitted a separate linear ridge classifier at each block to predict TOOL, CLARIFY or OUT_OF_SCOPE from the final prompt token. Block 9 of the frozen model scored 49/52 on this three-way task. After one epoch, the final-block classifier for ScrapLoRA classified 12/17 decision examples correctly while free generation got 0/17. Placing adapters at blocks 10, 13, 15, 16 and 17, selected by gains in balanced probe accuracy after all-block training among the last nine blocks, scored 13/52 in generation. We retained the original v1 layout and loss for the longer runs.

### Three-epoch validation and a separate routing experiment

All triples follow seed order 42 / 43 / 44. Tool calls require both the name and arguments to match. Unnecessary calls count parsed tool invocations on the 17 decision examples.

| System | Exact /52 | Tool /35 | CLARIFY /4 | OUT_OF_SCOPE /13 | Unnecessary calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| All-block LoRA | 42 / 36 / 35 | 32 / 32 / 31 | 4 / 2 / 1 | 6 / 2 / 3 | 7 / 13 / 13 |
| ScrapLoRA v1 | 25 / 24 / 26 | 23 / 23 / 22 | 1 / 1 / 1 | 1 / 0 / 3 | 13 / 15 / 11 |
| ScrapLoRA v1 + block 9 classifier | 41 / 42 / 43 | 27 / 28 / 29 | 4 / 4 / 4 | 10 / 10 / 10 | 3 / 3 / 3 |

The classifier has 1,923 parameters. We fitted it once on training examples with standardized features and ridge penalty 64, folding normalization into the weights and bias. Block 9 precedes all v1 adapters, so the three runs share one classifier and identical routing decisions. For TOOL, we supplied the opening function-call token and let each saved adapter generate the remaining tokens greedily. For the other two routes, we returned the predicted label directly. No tools were executed.

Routing improved v1 by 16, 18 and 17 exact matches. All-block LoRA still produced more correct tool calls on every seed. This comparison changes the decoding procedure and adds a task-specific classifier. All-block LoRA used ordinary generation. The same validation data informed block selection, so independent evaluation on new prompt families is needed.

### Local measurement

Both training layouts used rank 8, alpha 16, dropout 0.05, microbatch size 1 and up to 16 accumulated examples per step. We projected the final response prediction positions plus one trailing position and excluded the latter from loss. Each seed used the same example order across layouts.

Before adding the classifier, v1 had a paired median of 12 additional errors. Sampled MPS tensor allocation fell by 28.50%, sampled driver allocation by 20.35%, and training time by 33.87%. We sampled synchronized stage boundaries during loading and training. Transient peaks can be missed, and these figures are not directly comparable with T4 peak VRAM. The separate classifier fit took about 20.4 seconds including feature extraction from the loaded model. End-to-end memory and latency for the combined system remain unmeasured.

[Study 3 aggregate metrics](scraplora-m2-results.json)

## Study 4 — ScrapLoRA on FunctionGemma

Routed ScrapLoRA used **32.9% less recorded training time** including router preparation, but produced **18 fewer exact matches** across 129 paired examples. Both runs used 6,652 training examples for three epochs. The historical 18-block MLX run resumed from a checkpoint after epoch one. ScrapLoRA used PyTorch MPS and seed 42.

### Training cost

| Measurement | Historical MLX LoRA | ScrapLoRA + router |
| --- | ---: | ---: |
| Trainable parameters | 1,898,496 | 208,005 |
| Adapter training | 5 h 44 min 33 s | 3 h 20 min 24 s |
| Router preparation and fitting | — | 30 min 39 s |
| Combined recorded time | 5 h 44 min 33 s | 3 h 51 min 03 s |

ScrapLoRA trained 204,800 adapter parameters in blocks 10, 11, 13, 16 and 17. A separate 3,205-parameter classifier read the frozen model's block 9 features. It selected TOOL, CLARIFY, OUT_OF_SCOPE, NO_ACTION or INVALID_ARGUMENT. For TOOL, the adapter generated the function name and arguments after a supplied opening token. The other four routes returned labels directly.

The MLX log reported a 2.91 GB peak. During adapter training, sampled MPS tensor and driver allocations reached 3.43 GB and 4.98 GB respectively. These counters cover different allocations, so this comparison cannot establish memory savings. Training intervals, parameter budgets, frameworks and decoding procedures also differ. The timing result describes these two runs and cannot isolate the effect of block placement.

### Paired evaluation

We matched inputs and expected outputs across both systems. The aggregate includes 44 development examples. A tool call must match both the function name and its arguments.

| Set | Examples | MLX exact | ScrapLoRA exact | MLX only | ScrapLoRA only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 44 | 40 | 35 | 6 | 1 |
| Focus | 59 | 54 | 43 | 13 | 2 |
| VMD | 26 | 22 | 20 | 5 | 3 |
| **Total** | **129** | **116 (89.9%)** | **98 (76.0%)** | **24** | **6** |

Both systems answered 92 examples correctly and both missed seven. Focus accounted for 11 of the 18 additional errors.

| Error type | MLX | ScrapLoRA |
| --- | ---: | ---: |
| Missed required call | 10 | 10 |
| Wrong tool | 2 | 10 |
| Wrong arguments | 1 | 1 |
| Call attempted when a decision was required | 0 | 6 |
| Wrong decision label | 0 | 4 |

The router made 20 of ScrapLoRA's 31 errors. It missed 10 required calls, attempted six unnecessary calls and assigned four incorrect decision labels. Of the 84 required calls, 74 reached the generator and 63 matched exactly. Correcting a routing error would still leave the generator responsible for selecting the tool and arguments.

Mean ScrapLoRA training loss per optimizer step fell from 0.258 to 0.105 to 0.079. The run did not record validation loss. A matched follow-up should use the same framework, memory counters and evaluation split, with both layouts evaluated with and without routing.

[Study 4 aggregate metrics](scraplora-functiongemma-study-4.json)

## Study 5 — ScrapLoRA v2 on FunctionGemma

On Apple M2, v2 cut recorded adapter training and router preparation time by **28.5%** compared with routed v1. Exact matches fell from **98 to 96 out of 129**. This is one run per version at seed 42 on the Study 4 data, including 44 development examples.

Both versions trained 204,800 adapter parameters in blocks 10, 11, 13, 16 and 17 and used a 3,205-parameter router. During the first epoch, v2 cached the outputs of the first ten frozen blocks in FP32. Later epochs reused those activations and sampled fewer examples at random while approximately preserving the distribution of expected answers.

| Measurement | Routed v1 | Routed v2 |
| --- | ---: | ---: |
| Examples by epoch | 6,652 / 6,652 / 6,652 | 6,652 / 4,989 / 3,326 |
| Optimizer steps | 1,248 | 936 |
| Forward block calls in adapter training | 359,208 | 186,256 |
| Adapter training | 3 h 20 min 24 s | 2 h 14 min 18 s |
| Including router preparation | 3 h 51 min 03 s | 2 h 45 min 08 s |
| Sampled MPS tensor allocation | 3.43 GB | 3.45 GB |
| Sampled MPS driver allocation | 4.98 GB | 4.99 GB |
| Development / Focus / VMD exact matches | 35 / 43 / 20 | 35 / 41 / 20 |

The two lost matches came from Focus. One prediction selected the wrong tool and one selected the wrong power mode. The router made identical decisions in both runs, including six unnecessary calls. Evaluation was recovered separately after training and is excluded from the recorded times.

The temporary cache used 18.26 GB of disk space. The schedule implies **48.15% fewer forward block calls** during adapter training. This count excludes backward passes, routing and other operations. We did not measure energy or total FLOPs. Sampled memory was essentially unchanged. Because caching and sampling changed together, this comparison cannot isolate their individual contributions.

[Study 5 aggregate metrics](scraplora-functiongemma-study-5.json)

## Study 6 — Qwen3-4B on an 8 GB Apple M2

ScrapLoRA V4 used **33.7% less peak MLX memory** and scored two fewer exact matches on 52 synthetic cases. Both methods used the same 4-bit MLX model, seed 42, Q/K/V/O projections, shared prompt computation, target-only logits and 1,872 updates. Three passes sampled 6,652, 4,989 and 3,326 examples in identical order across methods.

| Method | Trainable parameters | Peak MLX | Recorded training | Validation | Additional cases | Separate synthetic set |
|---|---:|---:|---:|---:|---:|---:|
| LoRA, 36 blocks, rank 8 | 5,898,240 | 5.18 GB | 17 h 00 min | 44/44 | 83/85 | 49/52 |
| V4, last five blocks, ranks 12/10/8/6/4 | 819,200 | 3.43 GB | 1 h 52 min | 42/44 | 78/85 | 47/52 |

Validation selected epoch 3 for LoRA and epoch 2 for V4. The historical 127/129 and 120/129 totals include those 44 validation cases. On the 85 additional cases V4 got 50/51 tool calls right and 28/34 decisions right. It made two unnecessary calls. The separate synthetic set covers 13 scenarios and does not establish real-world accuracy.

V4 reused a 1.14 GB disk cache for the frozen prefix. Its time includes precomputation. The all-block baseline recomputed activations during backpropagation to fit in memory. Evaluation, pauses between runs and some bookkeeping were excluded. Sleep, interruptions and background load can affect timings. This single run compares complete configurations. It cannot isolate the effect of individual changes or establish energy savings. No power samples were collected for these full runs.

[Study 6 aggregate metrics](scraplora-qwen3-study-6.json)

## Study 7 — ScrapLoRA V5 memory trade-off

On an 8 GB M2, V5 reduced peak MLX allocation during preparation and training from **3.43 GB to 1.78 GB** compared with V4. It split the frozen stack into two disk-backed stages and recomputed activations during backpropagation. Recorded time rose from 1 h 52 min to 2 h 20 min and the activation cache grew from 1.14 GB to 2.96 GB.

Both variants scored 42/44 on validation and 78/85 on additional cases. V5 scored 46/52 on a separate synthetic set, one fewer than V4. These are single-seed results. Peak MLX allocation excludes evaluation and is only part of total system memory.

[Technical report](scraplora-qwen3-study-7.md) · [Aggregate measurements](scraplora-qwen3-study-7.json)
