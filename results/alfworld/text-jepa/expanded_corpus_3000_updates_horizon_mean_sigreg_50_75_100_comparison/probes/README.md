# Horizon-mean SIGReg linear probes: 50, 75, 100

Current-state and one-step predicted-next-state probes for completed expanded-corpus models at **0, 100, 300, 600, 1,000, 2,000 and 3,000 updates**. All models use batch 64, peak LR .001, 300-update warmup/cosine decay, seed 42 and 192,000 processed windows. SIGReg averages discrepancies over encoded horizons 0–3, with no batch multiplier and detached prediction targets. The corpus contains 5,567 official-training trajectories / 42,078 windows. Only weights 75 and 100 require new readouts: six checkpoint-specific pairs each. Weight 50's complete seven-checkpoint curve and the shared initial readouts/predictions are reused; no world-model training is performed.

![Current-state and next-state probes](convergence.png)

Rows show current-state scores; predicted-next (solid) and encoded-next (dashed) against matched t+1 labels; prediction gain over copying the current latent on all transitions; and gain on transitions where the relevant state variable changes. Columns show holding accuracy, location exact-set accuracy and location macro positive F1. Markers are measured checkpoints connected without smoothing. The axes show each model's effective corpus passes and optimizer updates; the CSV also retains processed windows. Scores are decoded by the same checkpoint's current-state readout and its unchanged fitting-only normalization, with no next-state refitting. Encoded-next is a matched reference, not a guaranteed upper bound.

**Unchanged evaluation protocol.** All three weights use the original dataset's exact labels and histories, rather than a mixture of original and expansion examples. The seed-42 80/20 game-disjoint split contains 2,842 fitting / 711 evaluation games from the original 3,553 official-training trajectories. Current-state readouts use 22,946 fitting / 5,755 evaluation states. Current location panels use the 5,044 at-receptacle evaluation states. One-step evaluation uses 20,104 fitting / 5,044 evaluation transitions, including real no-ops and terminal targets. Changed-only evaluation contains 1,679 holding changes and 2,337 complete-location-set changes. All 27 co-located receptacle types can be true independently; no-receptacle states have every output false. No new labeling, split changes, official validation/test games or evaluation-selected hyperparameters.

**Readout recipe.** RoBERTa, observation/action heads and predictor remain frozen in evaluation mode, including saved BatchNorm statistics. Fit two affine sigmoid readouts per checkpoint using fitting-only mean/std, independent threshold .5, unweighted per-output mean BCE summed over outputs plus `0.5 * .001 * sum(W**2)`, unpenalized bias and CPU float64 L-BFGS/strong Wolfe with the unchanged nominal 300-iteration stopping recipe. Apply that same readout to predicted_next, encoded_next and latent_persistence and score each against the identical t+1 labels. Optimizer history, line-search measurements, per-type scores and baseline scores remain in the [CSV](metrics.csv).

The evaluation games were seen during world-model training. These are held-out readout scores within the training corpus, rather than unseen-environment generalization or control success. This single-seed comparison measures linear decodability; changed-only subsets are scored without refitting. Current holding and next holding use different matched sets (5,755 versus 5,044), so compare next-state methods within their matched group. Weight 50 is reused from its own 3,000-update run; no 1,000-update reference curves or other SIGReg conventions enter this comparison.

| SIGReg weight | Updates | Windows | Current holding | Current location exact set | Current location macro F1 | Predicted next holding | Predicted next location exact set | Predicted next location macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| 50 | 100 | 6,400 | 77.58% | 37.13% | 42.96% | 65.48% | 23.93% | 29.28% |
| 50 | 300 | 19,200 | 76.77% | 42.88% | 51.49% | 69.61% | 34.28% | 40.00% |
| 50 | 600 | 38,400 | 77.24% | 44.33% | 53.71% | 69.51% | 36.68% | 43.19% |
| 50 | 1,000 | 64,000 | 77.48% | 43.74% | 54.48% | 71.87% | 42.61% | 51.20% |
| 50 | 2,000 | 128,000 | 78.49% | 44.43% | 55.38% | 72.94% | 45.14% | 54.39% |
| 50 | 3,000 | 192,000 | 78.61% | 44.90% | 55.88% | 74.07% | 44.17% | 54.38% |
| 75 | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| 75 | 100 | 6,400 | 77.55% | 37.13% | 43.12% | 65.27% | 24.03% | 29.15% |
| 75 | 300 | 19,200 | 76.56% | 43.22% | 51.42% | 66.02% | 33.43% | 39.47% |
| 75 | 600 | 38,400 | 78.02% | 44.85% | 53.90% | 70.28% | 38.74% | 45.08% |
| 75 | 1,000 | 64,000 | 77.50% | 45.70% | 55.52% | 70.58% | 42.43% | 51.22% |
| 75 | 2,000 | 128,000 | 77.64% | 46.21% | 56.63% | 71.99% | 45.52% | 54.46% |
| 75 | 3,000 | 192,000 | 78.30% | 46.31% | 56.94% | 73.14% | 44.67% | 54.56% |
| 100 | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| 100 | 100 | 6,400 | 77.46% | 37.27% | 43.25% | 65.36% | 24.15% | 29.19% |
| 100 | 300 | 19,200 | 77.08% | 42.96% | 50.88% | 67.86% | 32.71% | 38.02% |
| 100 | 600 | 38,400 | 78.07% | 44.63% | 52.30% | 70.60% | 36.95% | 43.53% |
| 100 | 1,000 | 64,000 | 78.42% | 44.69% | 55.21% | 70.82% | 41.00% | 48.83% |
| 100 | 2,000 | 128,000 | 78.30% | 45.54% | 56.69% | 73.14% | 46.53% | 55.87% |
| 100 | 3,000 | 192,000 | 78.85% | 46.03% | 57.61% | 73.12% | 44.65% | 55.47% |

[Probe run, readouts and predictions](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_probes) · [Frozen source and input manifest](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_probes/run.json) · [Prediction/score verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison/probes/verification.json). Training losses remain in [the parent training report](../README.md); its CSV, figure and checkpoints are preserved.

## Interpretation at 3,000 updates

Current-state location exact-set accuracy is highest for weight 75 (46.31%), while current location macro positive F1 is highest for weight 100 (57.61%). For predicted next states, weights 75/100 reach 44.67%/44.65% location exact-set accuracy versus 44.17% for weight 50; macro positive F1 is 54.56%/55.47% versus 54.38%. Predicted-next holding accuracy is 74.07% for weight 50, 73.14% for 75 and 73.12% for 100. Thus there is no uniform winner across holding and location metrics; the modestly higher representation rank of weights 75/100 does not translate into uniformly better state probes. This single seed provides no uncertainty estimate.

Weights 75 and 100 have higher predicted-next location exact-set accuracy at update 2,000 than at 3,000 (45.52%→44.67% and 46.53%→44.65%). The table compares the common final checkpoint; no evaluation-based checkpoint selection or readout hyperparameter change was performed.

Prediction gains over copying the current latent on the variable-changing evaluation subsets are:

| SIGReg weight | Holding accuracy gain (pp) | Location exact-set gain (pp) | Location macro F1 gain (pp) |
| --- | ---: | ---: | ---: |
| 50 | 31.51 | 25.46 | 33.16 |
| 75 | 29.42 | 26.49 | 33.23 |
| 100 | 31.80 | 26.57 | 33.36 |

All gains use identical t+1 targets and the same readout and fitting normalization for prediction and persistence. Evaluation remains the original-dataset game split; expansion trajectories are used for world-model training, not added to this probe evaluation set.

[Independent prediction, per-label CSV and figure verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison/probes/independent_verification.json) · [Analysis of final readouts and persistence gains](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_probes/comparison_analysis.json). All saved predictions were rescored for 19 distinct checkpoint states; the 21 displayed points share step-zero artifacts. Fitting-only normalization, exact CSV values, all 12 plotted panels and reproduced image pixels were verified, and all three rendered figures were visually inspected.
