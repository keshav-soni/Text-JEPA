# Pooled SIGReg by training batch size

Batch 64 improved final holding accuracy at every measured horizon. On starts where holding differed three steps later, its accuracy reached **97.6%**, versus **78.8%** for batch 128. Location exact-set accuracy also increased at every final-checkpoint horizon, while location macro F1 favored batch 128 at steps 1–4 and batch 64 at steps 5–10.

Both runs used the same initialization (seed 42), 5,012 training episodes, and 384,000 training windows in identical order. Each consecutive pair of 64-window batches contains the same examples as one reference batch of 128, including across epoch boundaries. The smaller batch took 6,000 AdamW updates versus 3,000. Both schedules warmed up to LR 0.001 over 38,400 windows (600 versus 300 updates), followed by cosine decay. Weight-50 SIGReg pooled all four encoded positions, giving 256 vectors per batch at size 64 and 512 at size 128. The comparison measures the combined effect of batch size and update count at equal data exposure.

Readouts were fitted separately at each checkpoint using training states. The validation set, simulator labels, readout settings, recorded action sequences and scoring rules were identical. The figure rows pair checkpoints at 0, 128,000, 256,000 and 384,000 processed windows. Horizon 0 measures current-state readout and horizons 1–10 score open-loop predictions.

## Final checkpoint

Scores (%) are **batch 128 / batch 64**. Starts and games count the eligible validation examples for both models.

| Steps ahead | Starts | Games | Holding accuracy | Location exact set | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 89.4 / 98.5 | 56.5 / 59.9 | 51.9 / 54.4 |
| 1 | 5,451 | 351 | 87.6 / 98.0 | 52.5 / 54.6 | 50.6 / 49.9 |
| 2 | 4,896 | 351 | 85.8 / 97.4 | 54.2 / 55.2 | 49.8 / 49.7 |
| 3 | 4,341 | 351 | 84.1 / 96.8 | 54.0 / 55.7 | 49.3 / 48.1 |
| 4 | 3,786 | 347 | 82.4 / 96.2 | 53.1 / 54.3 | 47.2 / 46.2 |
| 5 | 3,241 | 316 | 82.6 / 95.7 | 50.8 / 54.3 | 41.8 / 47.0 |
| 6 | 2,764 | 298 | 81.8 / 96.0 | 51.9 / 55.3 | 39.7 / 45.1 |
| 7 | 2,322 | 259 | 82.6 / 95.9 | 52.5 / 54.5 | 39.0 / 43.8 |
| 8 | 1,963 | 225 | 84.5 / 95.7 | 51.5 / 53.0 | 37.7 / 41.9 |
| 9 | 1,671 | 182 | 83.9 / 95.5 | 49.4 / 51.3 | 32.2 / 39.1 |
| 10 | 1,464 | 153 | 84.2 / 95.4 | 48.1 / 49.9 | 30.2 / 34.8 |

At the trained three-step horizon, the table gives percentage-point differences (batch 64 minus batch 128).

| Metric | Difference (pp) | Paired 95% interval (pp) |
|---|---:|---:|
| Holding accuracy | +12.7 | +11.5 to +13.9 |
| Location exact set | +1.7 | +0.1 to +3.1 |
| Location macro F1 | -1.2 | -4.2 to +0.9 |

Intervals come from 2,000 paired resamples of whole eligible validation games per horizon. They quantify validation-game uncertainty for these two trained models. Variation across training seeds was not measured.

## Changes in the endpoint label

These subsets require the simulator label at the endpoint to differ from its value at the starting state. The holding and location subsets can have different sizes.

| Steps ahead | Holding starts | Holding accuracy | Location starts | Location exact set | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,284 | 74.0 / 99.2 | 2,054 | 30.5 / 36.0 | 37.9 / 39.7 |
| 3 | 1,792 | 78.8 / 97.6 | 3,103 | 42.0 / 45.4 | 45.6 / 45.1 |
| 10 | 486 | 78.6 / 96.1 | 1,160 | 37.1 / 40.1 | 28.2 / 32.1 |

![All validation starts at matched training exposure](comparison_all.png)

![Starts whose endpoint label differs from the starting label](comparison_changed.png)

[Matched scores, counts and differences](comparison.csv) · [Paired intervals at every horizon](paired_game_intervals.csv) · [Batch-64 readout scores and per-label support](batch_64/rollout_metrics.json) · [Batch-64 training and checkpoint provenance](batch_64/provenance.json) · [Batch-128 reference](../README.md)

To reproduce the candidate, use `--matched-batch-64` with the portable world-model preparation command. Prepare its probes from the completed training run. Generate the comparison with:

```bash
python scripts/compare_rollout_probes.py --pooled runs/rollout_probes \
    --batch-64 runs/rollout_probes_b64_6k \
    --out results/alfworld/text-jepa/heldout_rollout_probes
```
