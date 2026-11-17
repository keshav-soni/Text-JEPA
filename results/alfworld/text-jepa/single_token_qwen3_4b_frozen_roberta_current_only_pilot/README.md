# Frozen RoBERTa current-state reconstruction pilot

Completed 1,000-update baseline on the same 5,567 official-training trajectories / 58,779 states as the WM pilot. Frozen RoBERTa-base → non-padding token mean (768D) → trained 768→256→GELU→2560 adapter → one token for frozen Qwen3-4B. Seed 42, effective batch 64, 64,000 current examples, AdamW LR .001, 100-update warmup/cosine to1e-5, weight decay .01, clip 1. BF16 LLM / FP32 adapter. No future-state training or WM checkpoint use.

[Metrics](metrics.csv) · [Convergence](convergence.png) · [Run, checkpoints and normalization](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_frozen_roberta_current_only_pilot) · [Model revisions and recipe](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_frozen_roberta_current_only_pilot/run.json) · [256 generated examples](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_frozen_roberta_current_only_pilot/eval_001000_0_correct.json) · [Comparison](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/single_token_qwen3_4b_frozen_roberta_vs_wm_current_reconstruction/README.md)

![Convergence](convergence.png)

Fixed-panel CE is measured at initialization and every 100 updates. Free generation is evaluated only at update 1,000. No initialization/intermediate generation measurements are invented.

## Final current-state diagnostics

| Input | Control | CE | Exact match | Word F1 | Limit hits |
| --- | --- | ---: | ---: | ---: | ---: |
| Frozen RoBERTa | correct | 0.2425 | 31.25% | 0.7831 | 5.86% |
| Frozen RoBERTa | shuffled | 1.9221 | 0.00% | 0.2916 | 5.86% |
| Frozen RoBERTa | constant | 5.3034 | 0.00% | 0.0564 | 0.00% |
| WM mixed reference | correct | 0.5617 | 12.50% | 0.4993 | 10.16% |
| WM mixed reference | shuffled | 1.4614 | 0.39% | 0.2839 | 10.16% |
| WM mixed reference | constant | 1.8100 | 0.00% | 0.0507 | 100.00% |

Frozen-backbone exact match minus the existing WM reference is +18.75 percentage points. Interpret this as a descriptive readout comparison, not an isolated effect of WM training: baseline features are 768-dimensional masked-mean RoBERTa outputs versus a trained 64-dimensional WM state with learned attention pooling. The baseline adapter has 854,784 parameters versus 674,560 for the WM adapter. The baseline sees 64,000 current examples, while the reference sees 32,000 current plus 32,000 predicted examples. Their state sampling streams differ. Equal optimizer updates therefore do not mean equal current-state exposure.

Both inputs contain the same goal/history and latest observation, formatted by the original WM history builder (510-token history budget; 512-token RoBERTa input). Mean pooling includes non-padding special tokens and excludes padding. The raw backbone baseline uses no WM head, learned pooling, dimensionality reduction or future predictor. Both systems train a one-hidden-layer adapter to a single frozen Qwen3-4B input embedding, with thinking disabled, fixed fitting-pool feature normalization and raw latest-observation supervision.

All metrics are training-corpus diagnostics: no held-out split or unseen-game claims. The exact same 256 current-state example identities and targets are verified across methods. Greedy generation uses the same prompt and 387-token cap. Shuffled generation reuses identical prefixes in permuted order and is rescored against target observations. Constant generation is computed once and rescored across targets; teacher-forced loss is independently evaluated for every control.

## Completion and interpretation

The frozen-backbone baseline gives better current-observation reconstruction in this pilot: 31.25% exact match versus 12.50% for the existing WM adapter (+18.75 percentage points), and word F1 .7831 versus .4993. This experiment provides no reconstruction advantage for the WM representation under these particular readout recipes. It does not test future prediction, planning, or an otherwise matched causal effect of WM training.

On a matched example, the target is “You open the microwave 1. The microwave 1 is open. In it, you see nothing.” The backbone baseline reproduces it exactly; the WM adapter generates “You arrive at microwave 1. The microwave 1 is closed.” This illustrates a state error that word overlap alone can obscure; it is a selected example, not a summary of every error.

All 1,013 baseline CSV rows, 2,026 comparison CSV rows, 768 generated examples, matching target identities, final checkpoint, feature dimensions and normalization were independently verified. Both rendered figures were visually inspected. Detailed verification remains in the corresponding results archive; [baseline examples](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_frozen_roberta_current_only_pilot/eval_001000_0_correct.json) contain all 256 correct-prefix target/generated pairs.
