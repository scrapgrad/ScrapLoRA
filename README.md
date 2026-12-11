# ScrapLoRA experiments on FunctionGemma 270M

These experiments compare where LoRA adapters are placed and how that placement affects task accuracy and peak GPU memory. All runs used the same FunctionGemma checkpoint, an NVIDIA Tesla T4, FP32, and three training epochs per run.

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

## Measurement

Peak VRAM refers to PyTorch's peak allocated GPU memory during model loading, any calibration, and training. Evaluation is outside that interval. Validation token NLL is the mean negative log-likelihood of supervised response tokens under teacher forcing. The model revision and per-seed measurements are recorded in the JSON files.
