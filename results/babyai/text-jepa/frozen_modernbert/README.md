# BabyAI frozen ModernBERT world model

The world model predicts the 768-dimensional mean of the non-padding ModernBERT tokens. Training updates only the action head and residual predictor using three equally weighted latent mean squared errors.

The run used seed 42, a 512-token context and 6,000 minibatches of 64 three-action windows from 3,000 training episodes. Evaluation uses 500 held-out episodes (4,650 frames).

A train-fitted four-class linear softmax probe reads each label. Relative heading is (current facing − initial facing) modulo four, ordered same, right, opposite, left. Target distance is Manhattan distance to the nearest matching object, binned 0–1, 2, 3, and 4+ cells. Neither label enters the encoder. A forecast uses the start representation and recorded actions. Persistence reuses the start, and the encoded endpoint reads the actual future history.

## Forecasts through ten actions

![BabyAI test accuracy by rollout horizon for heading and distance, on all windows and changed-label windows](test_rollouts.png)

The figure uses the final checkpoint and its train-fitted probes. Each point includes every test start with enough recorded actions to reach that horizon. There are 4,150 one-action windows, 3,150 three-action windows and 696 ten-action windows. The lower panels include only windows where the target label differs between start and endpoint. The forecast, persistence and encoded endpoint use the same windows. Training used a three-action horizon.

At ten actions, 618 of the 696 endpoints (88.8%) are within one cell of the target. Always predicting that bin scores 88.8%, compared with 87.6% for the frozen-mean forecast. This endpoint mix matters when interpreting the rising distance curve.

[Counts and accuracy at every horizon](test_rollouts.csv) · [Evaluation and plotting script](../../../../scripts/plot_babyai_rollout_horizons.py)

## Held-out accuracy after 6,000 updates

| Target | Steps | Windows | Frozen mean | Persistence |
| --- | ---: | ---: | ---: | ---: |
| Relative heading | 0 | 4,650 | 63.2% | — |
| Relative heading | 1 | 4,150 | 56.0% | 44.6% |
| Relative heading | 3 | 3,150 | 38.9% | 26.2% |
| Distance bin | 0 | 4,650 | 68.6% | — |
| Distance bin | 1 | 4,150 | 63.4% | 60.0% |
| Distance bin | 3 | 3,150 | 63.8% | 44.6% |

## Initialization and changed endpoints

| Target | Subset | Initialization | After 6,000 updates |
| --- | --- | ---: | ---: |
| Relative heading | All | 24.3% | 38.9% |
| Relative heading | Changed | 21.0% | 34.6% |
| Distance bin | All | 16.6% | 63.8% |
| Distance bin | Changed | 23.4% | 53.0% |

The table above scores three-step forecasts. Changed windows have different start and endpoint labels. At one step the changed-heading subset consists of left and right turns.

![Three-action forecast and persistence accuracy at four training checkpoints](three_step_probes.png)

## Continuous distance

Mean absolute error is measured in grid cells on the same test frames.

| State | Mean absolute error |
| --- | ---: |
| Current state | 0.933 |
| One-action forecast | 0.944 |
| Persistence | 1.134 |

[Probe scores](fixed_mean_probe_metrics.json) · [Continuous distance and visibility slices](fixed_mean_distance_slices.json) · [Training configuration, checkpoint hash, and diagnostics](training.json)
