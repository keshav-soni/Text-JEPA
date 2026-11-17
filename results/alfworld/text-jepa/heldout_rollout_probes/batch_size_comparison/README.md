# Batch 32, 64 and 128 with pooled SIGReg

Batch 32 had the highest holding accuracy from zero through ten rollout steps. At three steps its advantage over batch 64 was 1.3 percentage points. It gained 0.6 points in location exact-set accuracy and lost 2.0 points in location macro F1 against batch 64, with both location intervals spanning zero. Batch 64 led on location macro F1 at every horizon from five through ten steps.

All three models trained on the same 384,000 windows, with identical initialization, game split and window order. Each run used peak LR 0.001 after 38,400 windows of warmup, followed by cosine decay. SIGReg used weight 50 and pooled the initial observation and three future observations. Each batch of 32 used one quarter of the corresponding reference batch of 128. The training logs were checked against the ordered window indices and learning rates at matched reference-batch boundaries. Batch-32 training took 5 min 34 s including feature caching, with probe evaluation timed separately. At equal exposure, changing batch size also changes the optimizer update count and the number of states in each SIGReg calculation.

| Batch | Optimizer updates | Warmup updates | Encoded states per SIGReg calculation | Probe checkpoints (updates) |
|---:|---:|---:|---:|---|
|32|12,000|1,200|128|0, 4,000, 8,000, 12,000|
|64|6,000|600|256|0, 2,000, 4,000, 6,000|
|128|3,000|300|512|0, 1,000, 2,000, 3,000|

Readouts were fitted on training states at each checkpoint and scored on the same 351 validation games. At every horizon each method uses identical eligible starts. Horizon zero scores the current encoded state. Longer horizons use the recorded actions without feeding subsequent observations back to the world model.

## Final scores

Each cell shows **batch 32 / batch 64 / batch 128** in percent.

| Steps ahead | Starts | Games | Holding accuracy | Location exact set | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 99.5 / 98.5 / 89.4 | 64.3 / 59.9 / 56.5 | 55.3 / 54.4 / 51.9 |
| 1 | 5,451 | 351 | 99.1 / 98.0 / 87.6 | 57.4 / 54.6 / 52.5 | 49.5 / 49.9 / 50.6 |
| 2 | 4,896 | 351 | 98.5 / 97.4 / 85.8 | 57.0 / 55.2 / 54.2 | 47.5 / 49.7 / 49.8 |
| 3 | 4,341 | 351 | 98.1 / 96.8 / 84.1 | 56.3 / 55.7 / 54.0 | 46.1 / 48.1 / 49.3 |
| 4 | 3,786 | 347 | 97.6 / 96.2 / 82.4 | 55.4 / 54.3 / 53.1 | 45.9 / 46.2 / 47.2 |
| 5 | 3,241 | 316 | 97.7 / 95.7 / 82.6 | 54.5 / 54.3 / 50.8 | 43.2 / 47.0 / 41.8 |
| 6 | 2,764 | 298 | 97.3 / 96.0 / 81.8 | 55.0 / 55.3 / 51.9 | 40.9 / 45.1 / 39.7 |
| 7 | 2,322 | 259 | 97.1 / 95.9 / 82.6 | 54.3 / 54.5 / 52.5 | 41.3 / 43.8 / 39.0 |
| 8 | 1,963 | 225 | 97.0 / 95.7 / 84.5 | 53.0 / 53.0 / 51.5 | 36.9 / 41.9 / 37.7 |
| 9 | 1,671 | 182 | 96.8 / 95.5 / 83.9 | 52.6 / 51.3 / 49.4 | 32.8 / 39.1 / 32.2 |
| 10 | 1,464 | 153 | 96.7 / 95.4 / 84.2 | 51.9 / 49.9 / 48.1 | 31.2 / 34.8 / 30.2 |

Three-step differences for batch 32, in percentage points. Intervals are paired 95% percentile intervals from 2,000 bootstrap resamples of whole eligible validation games. The intervals capture game-level variation conditional on this training seed.

| Metric | 32 minus 64 [95% interval] | 32 minus 128 [95% interval] |
|---|---:|---:|
| Holding accuracy | +1.3 [+0.7, +1.9] | +14.0 [+12.6, +15.3] |
| Location exact set | +0.6 [-1.1, +2.3] | +2.3 [+0.6, +4.1] |
| Location macro F1 | -2.0 [-4.0, +1.3] | -3.2 [-5.6, -0.4] |

## When the endpoint label changes

| Steps ahead | Holding starts | Holding accuracy | Location starts | Location exact set | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,284 | 100.0 / 99.2 / 74.0 | 2,054 | 39.1 / 36.0 / 30.5 | 41.2 / 39.7 / 37.9 |
| 3 | 1,792 | 99.9 / 97.6 / 78.8 | 3,103 | 46.1 / 45.4 / 42.0 | 42.8 / 45.1 / 45.6 |
| 10 | 486 | 98.1 / 96.1 / 78.6 | 1,160 | 42.0 / 40.1 / 37.1 | 29.2 / 32.1 / 28.2 |

## Checkpoints at equal training exposure

An additional probe at update 6,000 of the original batch-32 schedule measured three-step holding accuracy of 97.9%, location exact-set accuracy of 50.1% and location macro F1 of 40.8% after 192,000 windows. The second half of the run gained 0.1, 6.2 and 5.3 percentage points on these metrics respectively. [Midpoint comparison against the 6k and 12k checkpoints](batch_32/midpoint_6000/README.md)

Three-step rollout scores (%) are ordered batch 32 / batch 64 / batch 128.

| Training windows | Holding accuracy | Location exact set | Location macro F1 |
|---:|---:|---:|---:|
| 0 | 56.4 / 56.4 / 56.4 | 0.0 / 0.0 / 0.0 | 6.2 / 6.2 / 6.2 |
| 128,000 | 95.8 / 83.6 / 74.9 | 45.3 / 47.2 / 47.7 | 37.0 / 42.9 / 42.4 |
| 256,000 | 97.4 / 94.1 / 79.7 | 54.0 / 51.2 / 52.7 | 42.8 / 44.6 / 46.8 |
| 384,000 | 98.1 / 96.8 / 84.1 | 56.3 / 55.7 / 54.0 | 46.1 / 48.1 / 49.3 |

Each figure row corresponds to 0, 128,000, 256,000 or 384,000 processed windows.

![Three-batch rollout comparison](three_batches_comparison_all.png)

![Three-batch changed-label comparison](three_batches_comparison_changed.png)

[All three-way scores and counts](three_batches_comparison.csv) · [Paired intervals for all horizons](three_batches_paired_game_intervals.csv) · [Batch-32 per-label support and reference scores](batch_32/rollout_metrics.json) · [Batch-32 provenance](batch_32/provenance.json) · [Earlier batch 64 versus 128 report](batch_64_vs_128.md)

Prepare the new world model with `--matched-batch-32`, then train and evaluate using the [portable commands](../../../../../data/README.md). Run the following command to regenerate the comparison.

```bash
python scripts/compare_rollout_probes.py --pooled runs/rollout_probes \
    --batch-64 runs/rollout_probes_b64_6k --batch-32 runs/rollout_probes_b32_12k \
    --out results/alfworld/text-jepa/heldout_rollout_probes
```
