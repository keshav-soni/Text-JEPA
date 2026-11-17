# Training batch 64 for 6,000 or 12,000 updates

At the three-step training horizon, the 12k schedule gained 1.0 percentage point in holding accuracy and lost 4.0 points in location macro F1 relative to the 6k schedule. Most of this difference was already present at update 6,000. From the midpoint to the end of the 12k run, each three-step metric moved less than half a percentage point.

Both models started from the same seed-42 weights and saw identical batches through update 6,000. Training used the same game-grouped corpus split and pooled SIGReg with weight 50 over 256 encoded states per update. Each run used 600 warmup updates to reach a peak LR of 0.001, then cosine decay to its own endpoint. The longer run processed 768,000 windows and the shorter run processed 384,000. The final comparison includes both the extra exposure and the longer decay schedule.

The 12,000-update training run took 5 min 37 s from loading the prepared dataset through the final checkpoint. Probe fitting and evaluation ran afterward.

## Final held-out rollout scores

Each cell gives **6,000 / 12,000 updates** in percent. Horizon zero reads the encoded current state. Later horizons use the observed action sequence to roll forward without seeing future observations.

| Steps ahead | Starts | Games | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 98.5 / 99.2 | 59.9 / 59.8 | 54.4 / 55.1 |
| 1 | 5,451 | 351 | 98.0 / 99.1 | 54.6 / 54.0 | 49.9 / 50.8 |
| 2 | 4,896 | 351 | 97.4 / 98.7 | 55.2 / 53.8 | 49.7 / 47.7 |
| 3 | 4,341 | 351 | 96.8 / 97.8 | 55.7 / 54.6 | 48.1 / 44.1 |
| 4 | 3,786 | 347 | 96.2 / 96.8 | 54.3 / 54.5 | 46.2 / 43.6 |
| 5 | 3,241 | 316 | 95.7 / 96.6 | 54.3 / 53.8 | 47.0 / 41.4 |
| 6 | 2,764 | 298 | 96.0 / 96.1 | 55.3 / 54.6 | 45.1 / 38.7 |
| 7 | 2,322 | 259 | 95.9 / 95.7 | 54.5 / 55.6 | 43.8 / 39.4 |
| 8 | 1,963 | 225 | 95.7 / 95.6 | 53.0 / 54.2 | 41.9 / 35.1 |
| 9 | 1,671 | 182 | 95.5 / 95.1 | 51.3 / 52.8 | 39.1 / 32.9 |
| 10 | 1,464 | 153 | 95.4 / 95.2 | 49.9 / 50.9 | 34.8 / 30.9 |

Differences below are **12k minus 6k** in percentage points, with paired 95% intervals from 2,000 bootstrap resamples of validation games. Both models used one training seed.

| Steps ahead | Holding accuracy Δ | Location exact-set Δ | Location macro F1 Δ |
|---:|---:|---:|---:|
| 1 | +1.0 [+0.7, +1.5] | -0.7 [-1.9, +0.6] | +1.0 [-1.8, +3.8] |
| 3 | +1.0 [+0.5, +1.6] | -1.1 [-2.6, +0.3] | -4.0 [-6.3, -1.0] |
| 5 | +0.9 [+0.2, +1.6] | -0.5 [-2.2, +1.2] | -5.6 [-7.2, -3.2] |
| 10 | -0.2 [-1.1, +0.8] | +1.0 [-1.9, +3.6] | -3.9 [-7.0, +1.2] |

## Three-step rollout at shared checkpoints

| 6k run updates | 12k run updates | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 56.4 / 56.4 | 0.0 / 0.0 | 6.2 / 6.2 |
| 4,000 | 4,000 | 94.1 / 94.8 | 51.2 / 51.9 | 44.6 / 45.1 |
| 6,000 | 6,000 | 96.8 / 97.7 | 55.7 / 54.8 | 48.1 / 43.8 |
| 6,000 | 12,000 | 96.8 / 97.8 | 55.7 / 54.6 | 48.1 / 44.1 |

## Comparison with batches 32 and 128

Batch 32 and batch 64 each took 12,000 optimizer updates. Batch 64 processed twice as many windows. Batch 128 and batch 64 both processed the same ordered 768,000 windows with the same learning rate at each reference-batch boundary. Each reference batch of 128 was split across two batch-64 updates.

| Batch | Updates | Windows | Steps ahead | Starts | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 12,000 | 768,000 | 3 | 4,341 | 97.8 | 54.6 | 44.1 |
| 32 | 12,000 | 384,000 | 3 | 4,341 | 98.1 | 56.3 | 46.1 |
| 128 | 6,000 | 768,000 | 3 | 4,341 | 89.7 | 52.6 | 47.9 |
| 64 | 12,000 | 768,000 | 10 | 1,464 | 95.2 | 50.9 | 30.9 |
| 32 | 12,000 | 384,000 | 10 | 1,464 | 96.7 | 51.9 | 31.2 |
| 128 | 6,000 | 768,000 | 10 | 1,464 | 90.8 | 46.7 | 31.3 |

[Paired game intervals for both batch-size comparisons](cross_batch_intervals.csv)

## Starts where the endpoint label differs from the starting label

| Steps ahead | Holding starts | Holding accuracy | Location starts | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,284 | 99.2 / 99.9 | 2,054 | 36.0 / 35.2 | 39.7 / 41.6 |
| 3 | 1,792 | 97.6 / 99.9 | 3,103 | 45.4 / 44.6 | 45.1 / 41.9 |
| 5 | 1,245 | 97.7 / 99.7 | 2,197 | 40.6 / 41.3 | 40.8 / 35.3 |
| 10 | 486 | 96.1 / 96.9 | 1,160 | 40.1 / 41.6 | 32.1 / 29.1 |

![Held-out rollout scores by horizon and checkpoint](comparison_all.png)

![Held-out rollout scores when the label changed](comparison_changed.png)

[Comparison CSV](comparison.csv) · [All paired intervals](paired_game_intervals.csv) · [Per-label results for 12k](twelve_thousand_updates/rollout_metrics.json) · [12k run provenance](twelve_thousand_updates/provenance.json)

To reproduce the longer run, add `--batch-64-12k` to the [world-model preparation command](../../../../../data/README.md), then train and evaluate its four checkpoints. Generate the paired comparison with

```bash
python scripts/compare_rollout_probes.py --pooled runs/rollout_probes_b64_6k \
    --batch-64-12k runs/rollout_probes_b64_12k \
    --out results/alfworld/text-jepa/heldout_rollout_probes
```
