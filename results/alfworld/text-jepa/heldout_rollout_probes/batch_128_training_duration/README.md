# Training batch 128 for 3,000 or 6,000 updates

The longer schedule improved final holding accuracy at every horizon from zero to ten steps. At three steps, it reached 89.7% overall and 92.4% on the 1,792 starts where holding changed, up from 84.1% and 78.8% respectively. Most of the overall gain was already present at update 3,000 of the longer schedule (89.6%). Both location scores were 1.4 percentage points lower at the final three-step comparison.

Both models started from the same seed-42 weights and saw identical batches through update 3,000. Training used the same game-grouped corpus split and pooled SIGReg with weight 50 over 512 encoded states per update. Each run used 300 warmup updates to reach a peak LR of 0.001, then cosine decay to its own endpoint. The longer run processed 768,000 windows and the shorter run processed 384,000. The final comparison includes both the extra exposure and the longer decay schedule.

The 6,000-update training run took 5 min 37 s from dataset preparation through the final checkpoint. Probe fitting and evaluation ran afterward.

## Final held-out rollout scores

Each cell gives **3,000 / 6,000 updates** in percent. Horizon zero reads the encoded current state. Later horizons use the observed action sequence to roll forward without seeing future observations.

| Steps ahead | Starts | Games | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 89.4 / 96.6 | 56.5 / 57.5 | 51.9 / 53.0 |
| 1 | 5,451 | 351 | 87.6 / 95.9 | 52.5 / 52.9 | 50.6 / 50.7 |
| 2 | 4,896 | 351 | 85.8 / 92.5 | 54.2 / 54.0 | 49.8 / 49.3 |
| 3 | 4,341 | 351 | 84.1 / 89.7 | 54.0 / 52.6 | 49.3 / 47.9 |
| 4 | 3,786 | 347 | 82.4 / 87.0 | 53.1 / 51.6 | 47.2 / 45.2 |
| 5 | 3,241 | 316 | 82.6 / 87.3 | 50.8 / 50.4 | 41.8 / 41.9 |
| 6 | 2,764 | 298 | 81.8 / 88.2 | 51.9 / 51.3 | 39.7 / 39.4 |
| 7 | 2,322 | 259 | 82.6 / 89.6 | 52.5 / 51.1 | 39.0 / 39.6 |
| 8 | 1,963 | 225 | 84.5 / 90.1 | 51.5 / 49.3 | 37.7 / 37.1 |
| 9 | 1,671 | 182 | 83.9 / 90.7 | 49.4 / 47.8 | 32.2 / 31.6 |
| 10 | 1,464 | 153 | 84.2 / 90.8 | 48.1 / 46.7 | 30.2 / 31.3 |

Differences below are **6k minus 3k** in percentage points, with paired 95% intervals from 2,000 bootstrap resamples of validation games. Both models used one training seed.

| Steps ahead | Holding accuracy Δ | Location exact-set Δ | Location macro F1 Δ |
|---:|---:|---:|---:|
| 1 | +8.2 [+7.2, +9.3] | +0.4 [-0.7, +1.6] | +0.1 [-1.3, +1.1] |
| 3 | +5.7 [+4.6, +6.8] | -1.4 [-2.8, +0.0] | -1.4 [-3.4, +0.7] |
| 5 | +4.7 [+3.2, +6.1] | -0.4 [-2.1, +1.4] | +0.1 [-2.0, +1.6] |
| 10 | +6.6 [+4.4, +8.7] | -1.4 [-3.6, +1.0] | +1.1 [-3.6, +4.7] |

## Three-step rollout at shared checkpoints

| 3k run updates | 6k run updates | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 56.4 / 56.4 | 0.0 / 0.0 | 6.2 / 6.2 |
| 2,000 | 2,000 | 79.7 / 76.2 | 52.7 / 49.3 | 46.8 / 43.2 |
| 3,000 | 3,000 | 84.1 / 89.6 | 54.0 / 52.5 | 49.3 / 47.0 |
| 3,000 | 6,000 | 84.1 / 89.7 | 54.0 / 52.6 | 49.3 / 47.9 |

## Starts where the endpoint label differs from the starting label

| Steps ahead | Holding starts | Holding accuracy | Location starts | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,284 | 74.0 / 95.6 | 2,054 | 30.5 / 31.2 | 37.9 / 39.1 |
| 3 | 1,792 | 78.8 / 92.4 | 3,103 | 42.0 / 40.9 | 45.6 / 44.5 |
| 5 | 1,245 | 80.7 / 95.7 | 2,197 | 36.1 / 36.4 | 35.8 / 37.0 |
| 10 | 486 | 78.6 / 95.3 | 1,160 | 37.1 / 35.7 | 28.2 / 28.1 |

![Held-out rollout scores by horizon and checkpoint](comparison_all.png)

![Held-out rollout scores when the label changed](comparison_changed.png)

[Comparison CSV](comparison.csv) · [All paired intervals](paired_game_intervals.csv) · [Per-label results for 6k](six_thousand_updates/rollout_metrics.json) · [6k run provenance](six_thousand_updates/provenance.json)

To reproduce the longer run, add `--batch-128-6k` to the [world-model preparation command](../../../../../data/README.md), then train and evaluate its four checkpoints. Generate the paired comparison with

```bash
python scripts/compare_rollout_probes.py --pooled runs/rollout_probes \
    --batch-128-6k runs/rollout_probes_b128_6k \
    --out results/alfworld/text-jepa/heldout_rollout_probes
```
