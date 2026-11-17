# Batch 32 at the midpoint of its 12,000-update run

The original run saved checkpoints at 4,000 and 8,000 updates. We restored the 4,000-update checkpoint, including the optimizer, scheduler and RNG states, then replayed 2,000 updates with the frozen training source. The batch hashes, applied learning rates and all logged training metrics matched the original run at every replayed step. At update 6,000 the model had processed 192,000 training windows.

We fitted fresh linear probes on the training states and evaluated open-loop rollouts on held-out games using the original labels, split and fitting procedure. At horizon three, all four checkpoints share 4,341 starts from 351 games. Scores are percentages.

| Batch and updates | Training windows | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---|---:|---:|---:|---:|
| 32 at 6k of 12k | 192,000 | 97.9 | 50.1 | 40.8 |
| 64 at 6k of 6k | 384,000 | 96.8 | 55.7 | 48.1 |
| 128 at 6k of 6k | 768,000 | 89.7 | 52.6 | 47.9 |
| 32 at 12k of 12k | 384,000 | 98.1 | 56.3 | 46.1 |

## Differences at three steps

Entries give the batch-32 midpoint minus each reference in percentage points, with paired 95% percentile intervals from 2,000 whole-game bootstrap samples. These intervals describe variation over validation games for this training seed.

| Reference | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---|---:|---:|---:|
| 64 at 6k of 6k | +1.2 [+0.6, +1.8] | -5.6 [-7.4, -3.8] | -7.3 [-9.5, -4.2] |
| 128 at 6k of 6k | +8.2 [+6.9, +9.6] | -2.6 [-4.5, -0.7] | -7.1 [-9.3, -5.0] |
| 32 at 12k of 12k | -0.1 [-0.5, +0.3] | -6.2 [-7.6, -4.8] | -5.3 [-7.1, -3.8] |

## Midpoint by rollout horizon

| Steps ahead | Starts | Games | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 99.4 | 62.0 | 53.1 |
| 1 | 5,451 | 351 | 98.9 | 51.8 | 44.8 |
| 2 | 4,896 | 351 | 98.5 | 50.1 | 40.5 |
| 3 | 4,341 | 351 | 97.9 | 50.1 | 40.8 |
| 4 | 3,786 | 347 | 97.5 | 49.6 | 40.2 |
| 5 | 3,241 | 316 | 97.0 | 48.3 | 37.1 |
| 6 | 2,764 | 298 | 96.5 | 47.8 | 31.7 |
| 7 | 2,322 | 259 | 96.1 | 46.9 | 32.3 |
| 8 | 1,963 | 225 | 96.3 | 46.1 | 29.1 |
| 9 | 1,671 | 182 | 96.0 | 45.0 | 26.5 |
| 10 | 1,464 | 153 | 95.8 | 42.5 | 24.8 |

[Comparison across all horizons and changed-label starts](comparison.csv) · [Paired game intervals](paired_game_intervals.csv) · [Per-label scores and support](rollout_metrics.json) · [Checkpoint provenance](provenance.json)

[Rollout, encoded-state and persistence curves](rollout_all.png) · [Curves on changed-label starts](rollout_changed.png)
