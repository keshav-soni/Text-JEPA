# State-probe performance over world-model training

Frozen batch-64 Text-JEPA encoders at **0, 100, 300, 600 and 1,000 updates**, for SIGReg weights **10, 25, 50**, LR 1e-3, seed 42, original warmup/cosine schedule and no SIGReg batch multiplier. No new world-model training. This is a new companion experiment to the [completed final-checkpoint comparison](../linear_state_probes_holding_receptacle_sigreg_10_25_50/README.md); that experiment retains its identity and scores.

Use the existing labels and fixed game-disjoint **2,842/711 training-trajectory split**, with **22,946 fitting / 5,755 evaluation states**. The 27 independent location labels mark all co-located types true, and all false away from receptacles. Location headline scores use **5,044 evaluation states at receptacles**. No official validation/test episodes; the encoder was trained on this full training corpus. This evaluates readout generalization within that corpus, not world-model generalization to unseen games.

Step 0 was **reconstructed**, not loaded from a saved training checkpoint: seed 42, the original model constructor/source, original CUDA runtime and pretrained RoBERTa. Recorded original initialization diagnostics match within rtol 5e-4 / atol 1e-7. All three training configurations have identical initialization recipes and original diagnostics, so one reconstructed observation head and its two fitted probes are shared across the three curves. RoBERTa is pretrained and frozen; this baseline randomizes the observation projection head. Initial BatchNorm running statistics are the constructor defaults, with no recalibration. See the [reconstruction validation](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50/initialization_validation.json).

Each new checkpoint gets a **fresh** independent sigmoid linear readout: fitting-only standardization, per-output mean binary cross-entropy summed over outputs plus `0.5 × 0.001 × sum(W²)`, unpenalized biases, CPU float64 L-BFGS with strong-Wolfe search, nominal 300 iterations checked between calls of up to five iterations, threshold 0.5. This is the unchanged prior probe recipe; no evaluation-based fitting or hyperparameter selection. All encoders are in evaluation mode with their saved BatchNorm statistics and are frozen. The original **1,000-update** features, readout weights, predictions and scores are reused exactly. Input formatting/tokenization is checked against every prior token hash; preflight also reproduces the prior final-checkpoint features on the first 512 states.

**Epochs** on the figure are effective corpus passes: `updates × 64 / 18,042` training windows, reaching approximately **3.55** at 1,000 updates. The sampler drops incomplete batches, so its shuffled epochs contain 281 updates; `sampler_epochs` is separately retained in the CSV. This exposure axis is not the readout optimizer iteration count.

| Encoder SIGReg | Updates | Processed windows | Effective epochs | Holding accuracy | Location balanced accuracy | Location exact-set accuracy | Location macro positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0 | 0 | 0.000 | 83.08% | 70.71% | 41.22% | 50.74% |
| 10 | 100 | 6,400 | 0.355 | 75.71% | 67.84% | 37.11% | 43.66% |
| 10 | 300 | 19,200 | 1.064 | 75.86% | 70.18% | 39.81% | 49.08% |
| 10 | 600 | 38,400 | 2.128 | 73.94% | 70.87% | 40.50% | 50.50% |
| 10 | 1000 | 64,000 | 3.547 | 73.52% | 70.42% | 40.11% | 49.28% |
| 25 | 0 | 0 | 0.000 | 83.08% | 70.71% | 41.22% | 50.74% |
| 25 | 100 | 6,400 | 0.355 | 77.58% | 68.43% | 38.36% | 44.94% |
| 25 | 300 | 19,200 | 1.064 | 76.28% | 71.37% | 42.11% | 51.62% |
| 25 | 600 | 38,400 | 2.128 | 76.19% | 72.71% | 43.42% | 53.53% |
| 25 | 1000 | 64,000 | 3.547 | 76.54% | 73.24% | 43.75% | 53.90% |
| 50 | 0 | 0 | 0.000 | 83.08% | 70.71% | 41.22% | 50.74% |
| 50 | 100 | 6,400 | 0.355 | 78.58% | 68.97% | 39.57% | 45.98% |
| 50 | 300 | 19,200 | 1.064 | 76.84% | 72.07% | 43.40% | 52.39% |
| 50 | 600 | 38,400 | 2.128 | 77.39% | 74.03% | 46.11% | 56.25% |
| 50 | 1000 | 64,000 | 3.547 | 76.32% | 74.08% | 46.47% | 55.59% |

**Observed training dynamics**

- SIGReg 10: holding accuracy **83.08% → 73.52%** (-9.56 percentage points); location macro positive F1 **50.74% → 49.28%** (-1.46 points). Highest observed location F1 among the five checkpoints: 50.74% at update 0.
- SIGReg 25: holding accuracy **83.08% → 76.54%** (-6.53 percentage points); location macro positive F1 **50.74% → 53.90%** (+3.16 points). Highest observed location F1 among the five checkpoints: 53.90% at update 1000.
- SIGReg 50: holding accuracy **83.08% → 76.32%** (-6.76 percentage points); location macro positive F1 **50.74% → 55.59%** (+4.85 points). Highest observed location F1 among the five checkpoints: 56.25% at update 600.

The zero-update representation already contains pretrained RoBERTa information. Changes relative to it measure linear accessibility under the fixed supervised readout recipe. A lower probe score does not establish that all information about the variable is absent or predict downstream control performance. The observed checkpoint maximum is descriptive; no readout hyperparameter or checkpoint was selected using evaluation scores.

Holding's fitting-selected constant predicts No: **53.15%** evaluation accuracy; fair random expectation **50.00%**, training-frequency random expectation **50.19%**. Location's all-false constant gives **96.10% per-output accuracy** at receptacles, illustrating negative-label imbalance. The best fitting-selected constant full set (fridge alone) gives **9.30% exact-set accuracy**; training-set random gives **5.75%** expected exact-set accuracy. Balanced accuracy for constant/random outputs is **50%**. The figure and CSV include appropriate constant/random references. Random F1 expectations are not approximated by ratios of expected counts.

![Held-out state-probe performance against world-model training](convergence.png)

[Metrics CSV](metrics.csv) retains all recorded readout optimizer/loss evaluations, score and per-type confusion-count rows, checkpoint identities, world-model updates/windows/epochs, readout optimizer iterations, and measured feature-extraction/initialization diagnostics. Step-zero measurements repeated across configurations are explicitly tagged shared. The figure shows held-out probe scores rather than world-model objectives; the [original training logs/checkpoints](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/run.json) and raw readout loss records remain linked below.

The five points describe linear accessibility under a fixed readout recipe. Current textual cues, short successful demonstrations, type co-location and a single encoder seed/split limit interpretation. High per-output accuracy can follow from predicting negatives; use exact-set accuracy, balanced accuracy and positive F1 together. Readout standardization makes initial small-magnitude features comparable; readout accuracy alone does not establish causal use of a state variable or rule out collapse in unmeasured directions.

- [Dynamics run, launch history, monitor PIDs/session IDs and receipts](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50/run.json)
- [Verified state labels and fixed split](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/run.json)
- [Frozen features and hashes](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50/features) · [Per-checkpoint readout weights/predictions/loss records](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50/points)
- [Detailed dynamics scores](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50/dynamics_scores.json) · [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50/verification.json)
- [SIGReg 10: original training source/checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10)
- [SIGReg 25: original training source/checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_25)
- [SIGReg 50: original training source/checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50)

Every saved prediction, fitting normalization, binary confusion count, score and final objective was independently recomputed before publication. The complete 15-point grid, original final-score reuse, zero game overlap, CSV round-trip and decoded PNG are verified. No encoder training, data relabeling or split change was performed.


[Matched one-step predicted-next-state evaluation and persistence comparison](../linear_state_probes_holding_receptacle_next_state_training_dynamics_sigreg_10_25_50/README.md). The current-state results above are preserved.
