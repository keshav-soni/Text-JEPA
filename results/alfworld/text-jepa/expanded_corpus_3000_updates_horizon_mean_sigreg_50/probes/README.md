# SIGReg-50 linear probes: initial-state versus horizon-averaged regularization

Probe the completed **3,000-update horizon-averaged SIGReg-50 expanded-corpus run** at updates **0, 100, 300, 600, 1,000, 2,000, 3,000**, alongside the existing SIGReg-50 reference runs. Only weight 50 is included. No world models were retrained. The **6 new trained checkpoints** have newly fitted current-state readouts; the shared step-zero readouts and all reference curves are reused from verified artifacts. Reference curves end at their last measured checkpoint; no points are extrapolated beyond their completed training budgets.

![Current-state and next-state probe comparison](convergence.png)

The four plot rows match the requested reference: current-state readout scores; predicted-next versus encoded-next on matched next-state targets; prediction gain over copying the current latent on all transitions; and that gain on variable-changing transitions. The columns show holding accuracy, location exact-set accuracy and location macro positive F1. Markers are measured checkpoints, with unsmoothed connecting guides. Curves retain optimizer updates and processed-window exposure; corpus populations differ, so equal updates are not equal corpus passes.

**Fixed protocol.** Reuse the same exact-replay oracle labels, tokenized histories and seed-42 80/20 split by game on the original 3,553 official-training trajectories: 2,842 fitting / 711 evaluation games; 22,946 fitting / 5,755 evaluation current states. No game overlap, new labeling, official validation/test episodes or evaluation-based hyperparameter selection. All 27 co-located receptacle types can independently be true; no-receptacle states have every type false. Location current-state panels evaluate the 5,044 at-receptacle states.

RoBERTa and all world-model components are frozen in evaluation mode, including saved BatchNorm statistics. At each checkpoint, fit two affine sigmoid readouts on current-state latents, with fitting-only mean/std, independent threshold .5, unweighted mean BCE per output summed over outputs plus `0.5 * .001 * sum(W**2)`, unpenalized bias, CPU float64 L-BFGS/strong Wolfe and the unchanged nominal 300-iteration stopping recipe. All optimizer and line-search observations remain in the CSV.

**Matched next states.** Apply the same checkpoint's fitted current-state readout and unchanged normalization to `predictor(z_t, action_encoder(a_t))`, actual encoded `z_(t+1)`, and copied `z_t`. Compare all three against exactly the same t+1 labels, retaining no-ops and terminal targets. There are 20,104 fitting / 5,044 evaluation transitions. Changed-only evaluation subsets contain 1,679 holding changes / 2,337 complete-location-set changes; no readouts are refitted on these subsets. Current holding includes initial states (5,755), so it is not interchangeable with matched next-state holding (5,044). Encoded-next is a reference, not a guaranteed upper bound.

Expanded runs use 42,078 training windows, versus 18,042 for the original baseline. Every 1,000 updates processes 64,000 windows, about 1.521 expanded-corpus versus 3.547 original-corpus passes. The 3,000-update run processes 192,000 windows (4.563 expanded-corpus passes) and stretches the same 10% warmup/cosine rule to a 300-update warmup. Its comparison with a completed 1,000-update run therefore changes both training exposure and the LR schedule; equal updates also need not follow the same LR trace. The original-corpus baseline additionally changes the training mixture. The probe evaluation games were seen during world-model training, so these scores test held-out readouts within the training corpus, not unseen-environment generalization or control success. Single seed, linear decodability, textual shortcuts and a fixed threshold limit interpretation.

| Method | Updates | Windows | Current holding | Current location exact set | Current location macro F1 | Predicted next holding | Predicted next location exact set | Predicted next location macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIGReg 50 · original | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| SIGReg 50 · original | 100 | 6,400 | 78.58% | 39.57% | 45.98% | 70.10% | 31.13% | 35.68% |
| SIGReg 50 · original | 300 | 19,200 | 76.84% | 43.40% | 52.39% | 67.07% | 40.13% | 44.81% |
| SIGReg 50 · original | 600 | 38,400 | 77.39% | 46.11% | 56.25% | 70.58% | 44.71% | 51.23% |
| SIGReg 50 · original | 1000 | 64,000 | 76.32% | 46.47% | 55.59% | 69.53% | 45.20% | 53.81% |
| SIGReg 50 · expanded | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| SIGReg 50 · expanded | 100 | 6,400 | 75.97% | 36.42% | 43.39% | 64.39% | 25.28% | 30.20% |
| SIGReg 50 · expanded | 300 | 19,200 | 78.02% | 41.28% | 50.63% | 71.29% | 37.81% | 43.35% |
| SIGReg 50 · expanded | 600 | 38,400 | 77.83% | 43.40% | 52.99% | 72.44% | 40.62% | 48.36% |
| SIGReg 50 · expanded | 1000 | 64,000 | 78.14% | 43.62% | 53.23% | 73.43% | 42.62% | 50.21% |
| SIGReg 50 · horizon mean · 1k budget | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| SIGReg 50 · horizon mean · 1k budget | 100 | 6,400 | 76.65% | 37.71% | 44.57% | 65.17% | 24.92% | 29.77% |
| SIGReg 50 · horizon mean · 1k budget | 300 | 19,200 | 75.48% | 40.98% | 49.84% | 66.93% | 33.11% | 40.35% |
| SIGReg 50 · horizon mean · 1k budget | 600 | 38,400 | 77.45% | 43.16% | 52.78% | 69.83% | 38.94% | 46.51% |
| SIGReg 50 · horizon mean · 1k budget | 1000 | 64,000 | 77.15% | 43.32% | 53.36% | 70.76% | 42.55% | 50.06% |
| SIGReg 50 · horizon mean · 3k budget | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| SIGReg 50 · horizon mean · 3k budget | 100 | 6,400 | 77.58% | 37.13% | 42.96% | 65.48% | 23.93% | 29.28% |
| SIGReg 50 · horizon mean · 3k budget | 300 | 19,200 | 76.77% | 42.88% | 51.49% | 69.61% | 34.28% | 40.00% |
| SIGReg 50 · horizon mean · 3k budget | 600 | 38,400 | 77.24% | 44.33% | 53.71% | 69.51% | 36.68% | 43.19% |
| SIGReg 50 · horizon mean · 3k budget | 1000 | 64,000 | 77.48% | 43.74% | 54.48% | 71.87% | 42.61% | 51.20% |
| SIGReg 50 · horizon mean · 3k budget | 2000 | 128,000 | 78.49% | 44.43% | 55.38% | 72.94% | 45.14% | 54.39% |
| SIGReg 50 · horizon mean · 3k budget | 3000 | 192,000 | 78.61% | 44.90% | 55.88% | 74.07% | 44.17% | 54.38% |

[All score, per-type, baseline and readout-optimization measurements](metrics.csv). Training-only world-model losses remain in [the parent training report](../README.md). This probe folder has its own run identity and does not replace the parent training CSV or convergence figure.

[Probe run and caches](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_probes) · [Source manifest](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_probes/run.json) · [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/probes/verification.json).

## Interpretation

At the completed 3,000-update checkpoint, current-state holding is **78.61%**, location exact-set accuracy **44.90%**, and location macro positive F1 **55.88%**. Against the completed 1,000-update horizon-averaged run, these increase by **1.46 / 1.59 / 2.51 percentage points**, respectively. Predicted-next holding is **74.07%** versus **70.76%** (+3.31 points); location exact-set accuracy is **44.17%** versus **42.55%** (+1.63 points), and macro positive F1 is **54.38%** versus **50.06%** (+4.32 points).

Within the longer run itself, predicted-next holding increases from **71.87% at update 1,000** to **72.94% at 2,000** and **74.07% at 3,000**. Predicted-next location exact-set accuracy moves **42.61% → 45.14% → 44.17%**; location F1 is **51.20% → 54.39% → 54.38%**. Location improvement is therefore not monotonic, and the highest measured location exact-set score of this run occurs at update 2,000. This observation does not alter the fixed probe recipe or select a new training run.

The completed expanded-corpus initial-state-only SIGReg-50 reference scores **73.43%** predicted-next holding, **42.62%** location exact set and **50.21%** location F1 at 1,000 updates. The longer horizon-averaged endpoint is higher on these diagnostics, with three times the training exposure and a different LR trace. The original-corpus reference retains higher final location exact-set accuracy (**45.20%** versus **44.17%**), while the longer run has higher location macro F1 (**54.38%** versus **53.81%**). The evidence supports improved diagnostics with the longer budget; it does not isolate horizon averaging as the cause or establish unseen-environment generalization.

On changed-only transitions at update 3,000, predicted-next holding accuracy is **51.76%**, versus **20.25%** from copying the current latent (+31.51 points). Location exact-set accuracy is **29.18%** versus **3.72%** (+25.46 points), and macro positive F1 is **41.62%** versus **8.46%** (+33.16 points). The gains over persistence are substantial, while the absolute scores show remaining errors on state changes. No readouts were fitted on these changed-only subsets.

[Detailed comparison](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_probes/analysis.json) · [Independent score and figure checks](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/probes/independent_verification.json) · [Verification script](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_probes/verify_publication_independent.py).
