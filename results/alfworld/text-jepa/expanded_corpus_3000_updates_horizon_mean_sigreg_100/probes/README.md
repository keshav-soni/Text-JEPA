# Horizon-mean SIGReg linear probes: 100

Current-state and one-step predicted-next-state probes for completed expanded-corpus models at **0, 100, 300, 600, 1,000, 2,000 and 3,000 updates**. All models use batch 64, peak LR .001, 300-update warmup/cosine decay, seed 42 and 192,000 processed windows. SIGReg averages discrepancies over encoded horizons 0–3, with no batch multiplier and detached prediction targets. The corpus contains 5,567 official-training trajectories / 42,078 windows. Only weights 75 and 100 require new readouts: six checkpoint-specific pairs each. Weight 50's complete seven-checkpoint curve and the shared initial readouts/predictions are reused; no world-model training is performed.

![Current-state and next-state probes](convergence.png)

Rows show current-state scores; predicted-next (solid) and encoded-next (dashed) against matched t+1 labels; prediction gain over copying the current latent on all transitions; and gain on transitions where the relevant state variable changes. Columns show holding accuracy, location exact-set accuracy and location macro positive F1. Markers are measured checkpoints connected without smoothing. The axes show each model's effective corpus passes and optimizer updates; the CSV also retains processed windows. Scores are decoded by the same checkpoint's current-state readout and its unchanged fitting-only normalization, with no next-state refitting. Encoded-next is a matched reference, not a guaranteed upper bound.

**Unchanged evaluation protocol.** All three weights use the original dataset's exact labels and histories, rather than a mixture of original and expansion examples. The seed-42 80/20 game-disjoint split contains 2,842 fitting / 711 evaluation games from the original 3,553 official-training trajectories. Current-state readouts use 22,946 fitting / 5,755 evaluation states. Current location panels use the 5,044 at-receptacle evaluation states. One-step evaluation uses 20,104 fitting / 5,044 evaluation transitions, including real no-ops and terminal targets. Changed-only evaluation contains 1,679 holding changes and 2,337 complete-location-set changes. All 27 co-located receptacle types can be true independently; no-receptacle states have every output false. No new labeling, split changes, official validation/test games or evaluation-selected hyperparameters.

**Readout recipe.** RoBERTa, observation/action heads and predictor remain frozen in evaluation mode, including saved BatchNorm statistics. Fit two affine sigmoid readouts per checkpoint using fitting-only mean/std, independent threshold .5, unweighted per-output mean BCE summed over outputs plus `0.5 * .001 * sum(W**2)`, unpenalized bias and CPU float64 L-BFGS/strong Wolfe with the unchanged nominal 300-iteration stopping recipe. Apply that same readout to predicted_next, encoded_next and latent_persistence and score each against the identical t+1 labels. Optimizer history, line-search measurements, per-type scores and baseline scores remain in the [CSV](metrics.csv).

The evaluation games were seen during world-model training. These are held-out readout scores within the training corpus, rather than unseen-environment generalization or control success. This single-seed comparison measures linear decodability; changed-only subsets are scored without refitting. Current holding and next holding use different matched sets (5,755 versus 5,044), so compare next-state methods within their matched group. Weight 50 is reused from its own 3,000-update run; no 1,000-update reference curves or other SIGReg conventions enter this comparison.

| SIGReg weight | Updates | Windows | Current holding | Current location exact set | Current location macro F1 | Predicted next holding | Predicted next location exact set | Predicted next location macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0 | 0 | 83.08% | 41.22% | 50.74% | 46.43% | 0.00% | 15.11% |
| 100 | 100 | 6,400 | 77.46% | 37.27% | 43.25% | 65.36% | 24.15% | 29.19% |
| 100 | 300 | 19,200 | 77.08% | 42.96% | 50.88% | 67.86% | 32.71% | 38.02% |
| 100 | 600 | 38,400 | 78.07% | 44.63% | 52.30% | 70.60% | 36.95% | 43.53% |
| 100 | 1,000 | 64,000 | 78.42% | 44.69% | 55.21% | 70.82% | 41.00% | 48.83% |
| 100 | 2,000 | 128,000 | 78.30% | 45.54% | 56.69% | 73.14% | 46.53% | 55.87% |
| 100 | 3,000 | 192,000 | 78.85% | 46.03% | 57.61% | 73.12% | 44.65% | 55.47% |

[Probe run, readouts and predictions](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_probes) · [Frozen source and input manifest](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_probes/run.json) · [Prediction/score verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_100/probes/verification.json). Training losses remain in [the parent training report](../README.md); its CSV, figure and checkpoints are preserved.

## Interpretation at 3,000 updates

Current holding is 78.85%, current location exact-set accuracy 46.03%, and current location macro positive F1 57.61%. Predicted-next holding is 73.12%, location exact-set accuracy 44.65%, and location macro positive F1 55.47%. Compared with weight 50, predicted-next location exact-set accuracy changes by +0.48 percentage points and location F1 by +1.09 points; predicted-next holding changes by -0.95 points. This single-seed result therefore presents a holding/location trade-off rather than uniform improvement.

Prediction gains over copying the current latent on the variable-changing evaluation subsets are:

| SIGReg weight | Holding accuracy gain (pp) | Location exact-set gain (pp) | Location macro F1 gain (pp) |
| --- | ---: | ---: | ---: |
| 100 | 31.80 | 26.57 | 33.36 |

All gains use identical t+1 targets and the same readout and fitting normalization for prediction and persistence. Evaluation remains the original-dataset game split; expansion trajectories are used for world-model training, not added to this probe evaluation set.

[Full weight-50/75/100 comparison](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison/probes/README.md). [Independent prediction, per-label CSV and figure verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_100/probes/independent_verification.json) · [Analysis of final readouts and persistence gains](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_probes/comparison_analysis.json). All saved predictions were rescored for 19 distinct checkpoint states; the 21 displayed points share step-zero artifacts. Fitting-only normalization, exact CSV values, all 12 plotted panels and reproduced image pixels were verified, and all three rendered figures were visually inspected.
