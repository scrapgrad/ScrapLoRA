# ScrapLoRA experiments on FunctionGemma 270M

These experiments compare where LoRA adapters are placed and how that placement affects task accuracy and peak GPU memory. All studies used the same FunctionGemma checkpoint and FP32. Studies 1 and 2 used an NVIDIA Tesla T4 and three epochs per run. Study 3 used Apple M2 with 8 GB of unified memory.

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
