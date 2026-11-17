# Held-out ALFWorld rollout probe comparisons

## Batch 64 for 6,000 or 12,000 updates

At three steps, the 12k schedule gained 1.0 percentage point in holding accuracy (97.8% versus 96.8%) and lost 4.0 points in location macro F1 (44.1% versus 48.1%). The 12k run already scored 97.7% and 43.8% on these measures at its 6k midpoint. At ten steps the two final checkpoints scored similarly on holding (95.2% versus 95.4%).

[Batch-64 duration report with midpoint and cross-batch comparisons](batch_64_training_duration/README.md) · [Rollout curves](batch_64_training_duration/comparison_all.png) · [Scores and sample counts](batch_64_training_duration/comparison.csv)

## Batch 128 for 3,000 or 6,000 updates

At the three-step training horizon, the 6k schedule reached **89.7% holding accuracy**, compared with **84.1%** for the 3k schedule. Three-step location exact-set accuracy was **52.6% versus 54.0%** and location macro F1 was **47.9% versus 49.3%**. The longer run had already reached 89.6% holding accuracy at its midpoint. Both runs used a 300-update warmup, then cosine decay to their respective endpoints.

[Duration comparison and paired game intervals](batch_128_training_duration/README.md) · [Rollout curves](batch_128_training_duration/comparison_all.png) · [Scores and sample counts](batch_128_training_duration/comparison.csv)

## Batch 32, 64 and 128 with pooled SIGReg

At equal exposure of 384,000 training windows, batch 32 had the highest holding accuracy at every rollout horizon. At three steps, holding accuracy reached **98.1%** for batch 32, **96.8%** for batch 64 and **84.1%** for batch 128. Batch 32 also scored highest on location exact-set accuracy at three steps (56.3%, 55.7%, 54.0%), while batch 128 led on location macro F1 (49.3%, versus 48.1% for batch 64 and 46.1% for batch 32). Batch 64 had the highest location macro F1 from steps 5 through 10. All three runs used the same initialization, window order and validation games.

[Batch-size report and paired intervals](batch_size_comparison/README.md) · [Rollout curves](batch_size_comparison/three_batches_comparison_all.png) · [Matched scores and counts](batch_size_comparison/three_batches_comparison.csv)

## Pooled versus horizon-mean SIGReg at batch 128

Pooled SIGReg produced higher held-out holding accuracy and location exact-set accuracy at every rollout horizon at update 3,000. At the three-step training horizon it also led on location macro F1. Both models already differ at horizon zero, so their rollout scores reflect differences in both the learned state representation and its predicted evolution.

The two runs used identical initial model parameters, data, game split, training code, optimizer, batch order and learning-rate schedule. Both used weight 50, batch 128 and seed 42. **Pooled** computes one SIGReg discrepancy over the 512 encoded states at positions 0–3. **Horizon mean** computes one discrepancy on 128 states at each position using the shared random projections, then averages the four losses. The same histories and simulator labels were used to fit a fresh pair of readouts for each checkpoint and evaluate steps 0–10.

## Final checkpoint

Each entry gives **pooled / horizon mean**. The first row measures current-state readout. Later rows measure open-loop rollout from the same validation starts for both models.

| Steps ahead | Starts | Games | Holding accuracy (%) | Location exact set (%) | Location macro F1 (%) |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 89.4 / 81.4 | 56.5 / 51.4 | 51.9 / 47.5 |
| 1 | 5,451 | 351 | 87.6 / 77.3 | 52.5 / 47.9 | 50.6 / 46.8 |
| 3 | 4,341 | 351 | 84.1 / 71.2 | 54.0 / 49.2 | 49.3 / 44.8 |
| 5 | 3,241 | 316 | 82.6 / 70.9 | 50.8 / 48.3 | 41.8 / 42.6 |
| 10 | 1,464 | 153 | 84.2 / 69.6 | 48.1 / 44.7 | 30.2 / 27.2 |

At three steps the pooled advantage was **12.9 percentage points** on holding accuracy (paired 95% interval **11.2–14.7**), **4.8** on location exact-set accuracy (**3.3–6.3**), and **4.4** on location macro F1 (**2.6–6.1**). Among starts where the holding label differed three steps later, holding accuracy was **78.8% / 45.4%**. The pooled advantage is therefore also present on actual changes of holding state.

Location macro F1 shows a less consistent ordering beyond the training horizon. At step 5 the horizon-mean score was 42.6% versus 41.8% for pooled. At step 10 pooled led by 3.0 points, with a paired interval spanning −1.6 to +6.0. Coverage falls from 351 games at step 3 to 153 at step 10.

Intervals use 2,000 paired bootstrap resamples of the eligible **games** at each horizon, retaining every eligible start from a sampled game and recomputing the fixed-vocabulary metrics. They describe validation-game uncertainty conditional on this single training seed. The CSVs express differences as **horizon mean minus pooled**.

![Comparison across all eligible starts](comparison_all.png)

![Comparison on starts with different initial and final labels](comparison_changed.png)

[Matched scores, counts and differences at every checkpoint and horizon](comparison.csv) · [Final-checkpoint paired game intervals](paired_game_intervals.csv) · [Horizon-mean per-label scores](horizon_mean/rollout_metrics.json) · [Horizon-mean encoded and persistence references](horizon_mean/rollout_all.png) · [Horizon-mean provenance](horizon_mean/provenance.json)

To repeat the comparison, add `--horizon-mean` to the portable world-model preparation command for the second run. Prepare and evaluate its probes with the same commands used for pooled training. Generate the matched CSVs, intervals and plots with:

```bash
python scripts/compare_rollout_probes.py --pooled runs/rollout_probes \
    --horizon-mean runs/horizon_mean_rollout_probes \
    --out results/alfworld/text-jepa/heldout_rollout_probes
```

## Pooled reference run

A single seed-42 run trained on 5,012 episodes from 3,202 games and evaluated on 555 episodes from 351 other games. The split groups trajectories by game ID and stratifies by task type. The training pool contains 37,737 overlapping three-step windows. AdamW processed 384,000 windows in 3,000 updates of batch 128, with peak LR 0.001, a 300-update warmup, cosine decay, weight decay 0.01 and gradient clipping at 1. SIGReg with weight 50 pools 512 encoded observation vectors per batch.

For each checkpoint, the holding and location readouts were fitted on current training states. Each rollout starts from a validation history and uses recorded actions without incorporating later observations. Horizon zero includes terminal states. At later horizons, only starts with sufficient remaining actions contribute. The encoded reference reads the actual future history. Persistence reads the starting latent. All three methods are scored on identical endpoint labels. Location exact set requires every co-located type to match. Macro positive F1 averages over all types in the training label vocabulary.

![All eligible starts](rollout_all.png)

![Starts with different initial and final labels](rollout_changed.png)

| Update | Steps ahead | Starts | Games | Holding accuracy | Location exact set | Location macro F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 6006 | 351 | 84.8% | 47.0% | 41.1% |
| 0 | 1 | 5451 | 351 | 60.1% | 0.0% | 13.4% |
| 0 | 3 | 4341 | 351 | 56.4% | 0.0% | 6.2% |
| 0 | 5 | 3241 | 316 | 61.7% | 0.0% | 5.1% |
| 0 | 10 | 1464 | 153 | 64.9% | 0.0% | 4.0% |
| 1000 | 0 | 6006 | 351 | 83.8% | 53.1% | 46.6% |
| 1000 | 1 | 5451 | 351 | 81.4% | 47.3% | 43.8% |
| 1000 | 3 | 4341 | 351 | 74.9% | 47.7% | 42.4% |
| 1000 | 5 | 3241 | 316 | 74.1% | 47.6% | 38.7% |
| 1000 | 10 | 1464 | 153 | 72.5% | 44.1% | 28.7% |
| 2000 | 0 | 6006 | 351 | 87.2% | 56.3% | 51.7% |
| 2000 | 1 | 5451 | 351 | 84.9% | 51.5% | 49.0% |
| 2000 | 3 | 4341 | 351 | 79.7% | 52.7% | 46.8% |
| 2000 | 5 | 3241 | 316 | 77.0% | 50.2% | 40.2% |
| 2000 | 10 | 1464 | 153 | 77.3% | 47.0% | 30.1% |
| 3000 | 0 | 6006 | 351 | 89.4% | 56.5% | 51.9% |
| 3000 | 1 | 5451 | 351 | 87.6% | 52.5% | 50.6% |
| 3000 | 3 | 4341 | 351 | 84.1% | 54.0% | 49.3% |
| 3000 | 5 | 3241 | 316 | 82.6% | 50.8% | 41.8% |
| 3000 | 10 | 1464 | 153 | 84.2% | 48.1% | 30.2% |

[Scores and counts at every horizon](rollout_metrics.csv) · [Per-label support, confusion counts and scores](rollout_metrics.json) · [Run identities](provenance.json)
