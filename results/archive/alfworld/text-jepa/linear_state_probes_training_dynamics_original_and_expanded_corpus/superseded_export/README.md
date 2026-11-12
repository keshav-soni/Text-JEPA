# Original and expanded corpus: checkpoint linear-probe dynamics

Adds the **expanded-corpus SIGReg-50 encoder** to the existing SIGReg-10/25/50 comparison, at **0, 100, 300, 600 and 1,000 world-model updates**. The [original experiment and figure](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50/README.md) retain their original identity and values. This is a separate experiment containing all four curves, not a replacement of the original three-run collection.

![Checkpoint probe comparison](convergence.png)

The purple dashed diamond curve is the expanded-corpus run. **Both x axes use common exposure units**: optimizer updates and processed windows, with batch 64 throughout. Effective corpus passes differ: 64,000 windows / 18,042 = 3.547 original-corpus passes versus 64,000 / 42,078 = 1.521 expanded-corpus passes. The CSV retains each curve's own `dataset_windows`, `effective_data_epochs` and drop-last sampler epochs. Placing both on an unqualified epoch axis would misstate equal-update exposure.

| Encoder | Updates | Processed windows | Own-corpus effective passes | Holding accuracy | Location balanced accuracy | Location exact-set accuracy | Location macro positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIGReg 10 · original | 0 | 0 | 0.000 | 83.08% | 70.71% | 41.22% | 50.74% |
| SIGReg 10 · original | 100 | 6,400 | 0.355 | 75.71% | 67.84% | 37.11% | 43.66% |
| SIGReg 10 · original | 300 | 19,200 | 1.064 | 75.86% | 70.18% | 39.81% | 49.08% |
| SIGReg 10 · original | 600 | 38,400 | 2.128 | 73.94% | 70.87% | 40.50% | 50.50% |
| SIGReg 10 · original | 1000 | 64,000 | 3.547 | 73.52% | 70.42% | 40.11% | 49.28% |
| SIGReg 25 · original | 0 | 0 | 0.000 | 83.08% | 70.71% | 41.22% | 50.74% |
| SIGReg 25 · original | 100 | 6,400 | 0.355 | 77.58% | 68.43% | 38.36% | 44.94% |
| SIGReg 25 · original | 300 | 19,200 | 1.064 | 76.28% | 71.37% | 42.11% | 51.62% |
| SIGReg 25 · original | 600 | 38,400 | 2.128 | 76.19% | 72.71% | 43.42% | 53.53% |
| SIGReg 25 · original | 1000 | 64,000 | 3.547 | 76.54% | 73.24% | 43.75% | 53.90% |
| SIGReg 50 · original | 0 | 0 | 0.000 | 83.08% | 70.71% | 41.22% | 50.74% |
| SIGReg 50 · original | 100 | 6,400 | 0.355 | 78.58% | 68.97% | 39.57% | 45.98% |
| SIGReg 50 · original | 300 | 19,200 | 1.064 | 76.84% | 72.07% | 43.40% | 52.39% |
| SIGReg 50 · original | 600 | 38,400 | 2.128 | 77.39% | 74.03% | 46.11% | 56.25% |
| SIGReg 50 · original | 1000 | 64,000 | 3.547 | 76.32% | 74.08% | 46.47% | 55.59% |
| SIGReg 50 · expanded | 0 | 0 | 0.000 | 83.08% | 70.71% | 41.22% | 50.74% |
| SIGReg 50 · expanded | 100 | 6,400 | 0.152 | 75.97% | 67.52% | 36.42% | 43.39% |
| SIGReg 50 · expanded | 300 | 19,200 | 0.456 | 78.02% | 71.26% | 41.28% | 50.63% |
| SIGReg 50 · expanded | 600 | 38,400 | 0.913 | 77.83% | 72.46% | 43.40% | 52.99% |
| SIGReg 50 · expanded | 1000 | 64,000 | 1.521 | 78.14% | 72.75% | 43.62% | 53.23% |

All points use the **same 28,701 labeled histories**, original game-disjoint **2,842/711 probe fitting/evaluation split**, **22,946 fitting / 5,755 evaluation states**, seed 42. Location headline panels use the same **5,044 evaluation states at receptacles**. Twenty-seven independent type labels mark every co-located type true, and all types false away from receptacles. No relabeling, split change, official validation/test games or new JEPA training. These games were seen during JEPA training; this measures held-out-readout performance within those games, not world-model generalization to unseen games.

Only updates **100, 300 and 600** needed new readouts: three frozen checkpoint heads and six fitted linear probes. The shared step-zero observation head is reconstructed under seed 42 and compared **tensor-for-tensor** with the original reconstructed initialization; diagnostics also reproduce the expanded run's saved pre-update values on its own diagnostic sample. Thus the existing step-zero readouts on the common histories are reused. The expanded [1,000-update readouts](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_expanded_corpus_sigreg_50/run.json) are reused exactly. Preflight reproduces both reused endpoints' features on the first 512 common states; all tokenized input hashes match the original study.

Every checkpoint uses frozen pretrained RoBERTa and its own observation-head BatchNorm evaluation statistics. Fresh linear sigmoid readouts use fitting-only standardization, independent threshold .5, unweighted per-output mean binary cross-entropy summed across outputs plus `0.5 × .001 × sum(W²)`, unpenalized biases, CPU float64 L-BFGS with strong Wolfe and nominal 300 iterations. No evaluation-based hyperparameter selection. The original 510-token history budget / 512 model input limit is retained; action t and oracle labels never enter H_t. All original curves, baselines and final-checkpoint readouts are reused; no encoder weights are updated.

[Metrics CSV](metrics.csv) preserves all recorded readout optimizer summaries, line-search loss evaluations, aggregate/per-type scores and confusion counts, exposure identities and available feature-extraction diagnostics. Step-zero shared measurements and reused final readouts are labeled. The figure shows measured checkpoint scores, not inferred intermediate values; connecting lines are guides. Appropriate fitting-selected constant and exact-random accuracy baselines are retained. High location bit accuracy largely reflects negative-label imbalance; consider positive F1, balanced and exact-set accuracy together. Single seed/split, textual shortcuts and trajectory-mixture changes limit interpretation.

- [New run, frozen source, initialization validation and missing-checkpoint readouts](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_original_and_expanded_corpus).
- [Original checkpoint study](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50); [shared labels, split and baselines](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50); [reused expanded final probes](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_expanded_corpus_sigreg_50).
- [Initialization equality and diagnostic validation](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_original_and_expanded_corpus/initialization_validation.json); [independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_training_dynamics_original_and_expanded_corpus/verification.json); [full scores](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_training_dynamics_original_and_expanded_corpus/dynamics_scores.json).

The new checkpoint predictions are reconstructed from saved features and readout weights; fitting normalization, labels, per-type confusion counts and final objectives are independently rescored. Original data, checkpoints and results are preserved. No commits or pushes.

## Expanded-curve observations

Expanded-corpus holding accuracy at updates 0/100/300/600/1000 is **83.08 / 75.97 / 78.02 / 77.83 / 78.14%**. At-receptacle location macro F1 is **50.74 / 43.39 / 50.63 / 52.99 / 53.23%**. The early decline is followed by recovery. By update 1,000, holding is **1.82 percentage points above** the original-corpus SIGReg-50 encoder, while location macro F1 is **2.36 points below** it. The expanded curve remains below the original SIGReg-50 location curve at every measured nonzero checkpoint. These are descriptive, single-seed results on the common probe split; no unseen-game or causal improvement claim is made.

Only three new checkpoint points were fitted. Production feature extraction reused the preflight's first 512 states and the shared backbone for all three heads. All new readout objectives, predictions and confusion counts passed independent verification. The original 90 score rows and original figure were preserved exactly.

[Additional independent checks](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_training_dynamics_original_and_expanded_corpus/independent_verification.json) · [Initialization validation](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_training_dynamics_original_and_expanded_corpus/initialization_validation.json) · [Launch manifest and persistent monitoring receipts](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_training_dynamics_original_and_expanded_corpus/run.json).


[Matched one-step predicted-next-state evaluation and persistence comparison](../linear_state_probes_next_state_dynamics_original_and_expanded_corpus/README.md). The current-state results above are preserved.
