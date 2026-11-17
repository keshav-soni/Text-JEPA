# Frozen backbone versus trained WM: current observation reconstruction

Compare the new current-only frozen-RoBERTa adapter with the preserved mixed-supervision WM pilot. This is intentionally not a matched current-only WM-adapter experiment; the user selected reuse of the existing reference.

[Comparison metrics](metrics.csv) · [Comparison figure](convergence.png) · [Baseline](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/single_token_qwen3_4b_frozen_roberta_current_only_pilot/README.md) · [Original WM pilot](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/README.md)

![Comparison](convergence.png)

Training curves compare current-state CE, not mixed total objectives. Axes retain optimizer updates; CSV additionally records 32,000 versus 64,000 current-example exposure at update 1,000.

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
