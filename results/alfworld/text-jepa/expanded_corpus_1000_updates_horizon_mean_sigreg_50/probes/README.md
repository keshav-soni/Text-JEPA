# SIGReg-50 linear probes: initial-state versus horizon-averaged regularization

Compare the completed **horizon-averaged SIGReg-50 expanded-corpus run** with the existing **initial-state-only SIGReg-50 original- and expanded-corpus runs**, at updates **0, 100, 300, 600 and 1,000**. Only weight 50 is included. No world models were retrained. The four new trained checkpoints have newly fitted current-state readouts; the shared step-zero readouts and both baseline curves are reused from verified artifacts.

![Current-state and next-state probe comparison](convergence.png)

The four plot rows match the requested reference: current-state readout scores; predicted-next versus encoded-next on matched next-state targets; prediction gain over copying the current latent on all transitions; and that gain on variable-changing transitions. The columns show holding accuracy, location exact-set accuracy and location macro positive F1. Markers are measured checkpoints, with unsmoothed connecting guides. Curves retain optimizer updates and processed-window exposure; corpus populations differ, so equal updates are not equal corpus passes.

**Fixed protocol.** Reuse the same exact-replay oracle labels, tokenized histories and seed-42 80/20 split by game on the original 3,553 official-training trajectories: 2,842 fitting / 711 evaluation games; 22,946 fitting / 5,755 evaluation current states. No game overlap, new labeling, official validation/test episodes or evaluation-based hyperparameter selection. All 27 co-located receptacle types can independently be true; no-receptacle states have every type false. Location current-state panels evaluate the 5,044 at-receptacle states.

RoBERTa and all world-model components are frozen in evaluation mode, including saved BatchNorm statistics. At each checkpoint, fit two affine sigmoid readouts on current-state latents, with fitting-only mean/std, independent threshold .5, unweighted mean BCE per output summed over outputs plus `0.5 * .001 * sum(W**2)`, unpenalized bias, CPU float64 L-BFGS/strong Wolfe and the unchanged nominal 300-iteration stopping recipe. All optimizer and line-search observations remain in the CSV.

**Matched next states.** Apply the same checkpoint's fitted current-state readout and unchanged normalization to `predictor(z_t, action_encoder(a_t))`, actual encoded `z_(t+1)`, and copied `z_t`. Compare all three against exactly the same t+1 labels, retaining no-ops and terminal targets. There are 20,104 fitting / 5,044 evaluation transitions. Changed-only evaluation subsets contain 1,679 holding changes / 2,337 complete-location-set changes; no readouts are refitted on these subsets. Current holding includes initial states (5,755), so it is not interchangeable with matched next-state holding (5,044). Encoded-next is a reference, not a guaranteed upper bound.

Both expanded runs use 42,078 training windows, versus 18,042 for the original baseline. All process 64,000 windows at 1,000 updates, about 1.521 versus 3.547 corpus passes. The comparison between the two expanded runs isolates SIGReg scope with matching data/seed/schedule; the original-corpus baseline additionally changes the training mixture. The probe evaluation games were seen during world-model training, so these scores test held-out readouts within the training corpus, not unseen-environment generalization or control success. Single seed, linear decodability, textual shortcuts and a fixed threshold limit interpretation.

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
| SIGReg 50 · horizon mean (expanded) | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| SIGReg 50 · horizon mean (expanded) | 100 | 6,400 | 76.65% | 37.71% | 44.57% | 65.17% | 24.92% | 29.77% |
| SIGReg 50 · horizon mean (expanded) | 300 | 19,200 | 75.48% | 40.98% | 49.84% | 66.93% | 33.11% | 40.35% |
| SIGReg 50 · horizon mean (expanded) | 600 | 38,400 | 77.45% | 43.16% | 52.78% | 69.83% | 38.94% | 46.51% |
| SIGReg 50 · horizon mean (expanded) | 1000 | 64,000 | 77.15% | 43.32% | 53.36% | 70.76% | 42.55% | 50.06% |

[All score, per-type, baseline and readout-optimization measurements](metrics.csv). Training-only world-model losses remain in [the parent training report](../README.md). This probe folder has its own run identity and does not replace the parent training CSV or convergence figure.

[Probe run and caches](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50_probes) · [Source manifest](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50_probes/run.json) · [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_1000_updates_horizon_mean_sigreg_50/probes/verification.json).

## Final-checkpoint interpretation

On the same expanded training corpus, horizon-averaged SIGReg gives current holding **77.15%** versus **78.14%** for initial-state-only SIGReg; location exact-set accuracy is **43.32%** versus **43.62%**, and location macro positive F1 is **53.36%** versus **53.23%**. Predicted-next holding is **70.76%** versus **73.43%** (−2.68 percentage points); predicted-next location exact-set accuracy is **42.55%** versus **42.62%** (−0.08 points), and macro positive F1 is **50.06%** versus **50.21%**. This run does not show a consistent benefit from horizon averaging under these fixed probes.

The original-corpus SIGReg-50 reference retains the strongest location scores at update 1,000: **46.47%** current / **45.20%** predicted-next exact-set accuracy, versus **43.32% / 42.55%** for horizon averaging. The expanded initial-state-only run has the highest current and predicted-next holding scores of the three at this checkpoint. These are descriptive results from one seed and one game split; they do not establish significance or unseen-environment performance.

[Detailed comparison](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50_probes/analysis.json) · [Independent CSV/plot verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_1000_updates_horizon_mean_sigreg_50/probes/independent_verification.json) · [Independent verification script](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50_probes/verify_publication_independent.py).
