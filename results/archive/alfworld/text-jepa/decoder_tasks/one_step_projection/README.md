# Training the ALFWorld projection on one-step observation forecasts

Can the frozen Qwen decoder read a predicted latent more accurately if its projection learns from the same kind of latent? For each training transition, the frozen Figure 2 dynamics model takes the encoded predecessor history and recorded action. Only its predicted successor latent is projected into Qwen. The recorded successor observation supplies the text target. Longer evaluation rollouts run open-loop from one observed start.

All three projections use the same initialization recipe, normalization, state-question and action-masked inverse examples, optimizer, and 3,000 updates with 64,000 draws per family. The published Figure 2 projection reconstructs observations from encoded states and includes reset observations. The two new projections use identical draws from the 47,761 training transitions. The matched control sees the encoded successor, including its observation. The forecast projection sees the one-step predicted successor. Only the projection is trainable.

## Observation word F1 on dynamics rollouts

The evaluation uses the original Figure 2 ALFWorld valid_seen split. Scores are percentages. Differences are percentage points with 95% intervals from 2,000 paired resamples of games. Each horizon has its own eligible windows.

| Actions | Windows | Games | Figure 2 | Matched encoded control | Forecast projection | Change vs Figure 2 (95% CI) | Change vs matched control (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 952 | 140 | 61.46 | 62.30 | 62.50 | +1.04 (-0.46, +2.63) | +0.20 (-1.19, +1.64) |
| 2 | 812 | 140 | 65.60 | 66.03 | 65.18 | -0.43 (-1.88, +1.03) | -0.86 (-2.38, +0.65) |
| 3 | 672 | 140 | 67.64 | 67.75 | 66.85 | -0.79 (-2.49, +0.91) | -0.90 (-2.70, +0.84) |
| 5 | 392 | 134 | 67.28 | 66.93 | 67.12 | -0.17 (-1.94, +1.63) | +0.18 (-1.64, +2.01) |
| 10 | 5 | 5 | 86.67 | 86.67 | 91.11 | +4.44 (+0.00, +13.33) | +4.44 (+0.00, +13.33) |

For exact string match at one action, Figure 2 scores 24.68%, the matched control 25.32%, and the forecast projection 25.21%.

## Reading the observed endpoint

On the same one-action windows, the encoded endpoint includes the true successor observation. Its word F1 shows how each projection reads an observed state after training.

- Figure 2 scores 75.78%.
- Matched encoded control scores 74.79%.
- Forecast projection scores 66.83%.

## Other Figure 2 tasks at three actions

The inverse-action panel uses the observed masked pair, following the published figure. The state questions use the three-step rollout.

| Task | Figure 2 | Matched encoded control | Forecast projection |
|---|---:|---:|---:|
| Inverse action | 53.87% | 50.60% | 50.30% |
| Agent location | 71.13% | 65.03% | 65.62% |
| Held object | 55.36% | 54.91% | 57.44% |
| Previous command validity | 87.80% | 87.95% | 87.80% |
| Object location | 55.36% | 55.06% | 54.61% |

![Scores over rollout horizon](comparison.png)

[Vector figure](comparison.pdf) · [Paired scores](paired_metrics.csv) · [Training and evaluation provenance](comparison_provenance.json) · [Forecast projection, all input conditions](forecast/metrics.csv) · [Matched control, all input conditions](encoded_control/metrics.csv)

The intervals quantify variation across held-out games for these checkpoints. Each projection was trained with seed 42. Only five games contribute at horizon ten.

[Training commands](../../../../../../runs/alfworld_forecast_projection/compare.sh) · [One-step feature preparation](../../../../../../scripts/prepare_alfworld_one_step_projection.py)
