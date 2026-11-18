# Frozen encoder comparison at batch 64

ModernBERT fit every history in the corpus. Its three-step holding accuracy increased by 0.8 percentage points. Location results were mixed. On the 787 three-step starts whose histories exceeded RoBERTa’s context, RoBERTa scored higher on both location measures. This subgroup comparison is descriptive.

Both runs used 6,000 updates (384,000 training windows), pooled SIGReg weight 50, peak LR 0.001, 600 warmup updates and the same cosine decay. The original RoBERTa-base run supplied the initial trainable heads, predictor and random states. Both observation and action encoders used their respective frozen backbone. The action budget was 32 tokens. The optimizer saw the same window indices at each step and each pair of probes was fitted on the same training states.

ModernBERT-base training took 6 min 16 s from the first data-ready event to the last checkpoint, including token-feature caching. Probe evaluation ran separately. These results come from seed 42.

## Current-state probes on the frozen backbone

At horizon zero, mean-pooled ModernBERT token states reached 98.8% holding accuracy, 82.8% location exact-set accuracy and 76.1% location macro F1. The 6k JEPA state reached 97.8%, 58.2% and 51.1%, respectively, with 64 dimensions versus 768 for the direct probes. [Direct CLS and mean comparison with paired intervals](direct_current_state/README.md)

Training the dynamics to predict the frozen token mean raised three-step location exact-set accuracy from 56.5% to 69.2% and macro F1 from 45.9% to 61.6%. [Fixed-mean dynamics comparison](modernbert_mean_dynamics/README.md)

## History lengths

Full causal histories include the task and the current observation. Lengths below include special tokens. Each model retained the goal-preserving sliding window and a final tokenizer cap.

| Encoder | Context limit | Training states over limit | Validation states over limit | Longest history |
|---|---:|---:|---:|---:|
| RoBERTa-base | 512 | 9,588 / 52,773 | 1,214 / 6,006 | 1,288 |
| ModernBERT-base | 8,192 | 0 / 52,773 | 0 / 6,006 | 1,293 |

## Final rollout scores

Cells show **RoBERTa / ModernBERT** in percent. At horizon zero the probes read the actual encoded starting observation. Subsequent horizons use recorded actions to advance the predicted state.

| Steps ahead | Starts | Games | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 98.5 / 97.8 | 59.9 / 58.2 | 54.4 / 51.1 |
| 1 | 5,451 | 351 | 98.0 / 97.6 | 54.6 / 53.2 | 49.9 / 48.9 |
| 2 | 4,896 | 351 | 97.4 / 97.6 | 55.2 / 55.2 | 49.7 / 47.0 |
| 3 | 4,341 | 351 | 96.8 / 97.6 | 55.7 / 56.5 | 48.1 / 45.9 |
| 4 | 3,786 | 347 | 96.2 / 97.6 | 54.3 / 55.3 | 46.2 / 44.2 |
| 5 | 3,241 | 316 | 95.7 / 97.3 | 54.3 / 54.0 | 47.0 / 42.6 |
| 6 | 2,764 | 298 | 96.0 / 96.7 | 55.3 / 53.3 | 45.1 / 42.5 |
| 7 | 2,322 | 259 | 95.9 / 96.5 | 54.5 / 53.4 | 43.8 / 42.9 |
| 8 | 1,963 | 225 | 95.7 / 96.4 | 53.0 / 51.6 | 41.9 / 43.4 |
| 9 | 1,671 | 182 | 95.5 / 96.6 | 51.3 / 48.7 | 39.1 / 39.2 |
| 10 | 1,464 | 153 | 95.4 / 96.4 | 49.9 / 44.9 | 34.8 / 36.3 |

Final differences in percentage points are ModernBERT minus RoBERTa. Brackets give paired 95% intervals from 2,000 bootstrap resamples of held-out games, conditional on this seed.

| Steps ahead | Holding accuracy Δ | Location exact-set Δ | Location macro F1 Δ |
|---:|---:|---:|---:|
| 1 | -0.4 [-1.3, +0.4] | -1.4 [-3.3, +0.6] | -0.9 [-3.7, +1.7] |
| 3 | +0.8 [+0.2, +1.5] | +0.8 [-1.2, +2.9] | -2.2 [-4.7, +0.9] |
| 5 | +1.6 [+0.9, +2.3] | -0.4 [-2.8, +2.1] | -4.4 [-6.8, +0.1] |
| 10 | +1.0 [+0.2, +1.8] | -5.0 [-9.6, -0.6] | +1.5 [-3.9, +7.9] |

## Three-step rollouts by starting history length

Groups use the full length of the **starting history** under the RoBERTa tokenizer. Both models are evaluated on identical starts within each group. Model weights, tokenization and available history all change between encoders, so this comparison cannot isolate the effect of clipping.

| RoBERTa starting history | Starts | Games | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---|---:|---:|---:|---:|---:|
| Fits in 512 tokens | 3,554 | 351 | 97.0 / 97.9 | 55.3 / 58.5 | 47.7 / 46.7 |
| Exceeds 512 tokens | 787 | 101 | 95.8 / 96.1 | 57.1 / 47.5 | 40.8 / 30.9 |

## Three-step rollout at each checkpoint

| Updates | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|
| 0 | 56.4 / 56.1 | 0.0 / 0.0 | 6.2 / 8.9 |
| 2,000 | 83.6 / 90.8 | 47.2 / 52.1 | 42.9 / 41.9 |
| 4,000 | 94.1 / 95.3 | 51.2 / 54.7 | 44.6 / 44.7 |
| 6,000 | 96.8 / 97.6 | 55.7 / 56.5 | 48.1 / 45.9 |

[All checkpoint scores](comparison.csv) · [Paired intervals](paired_game_intervals.csv) · [All horizons by starting length](final_by_starting_history.csv) · [Context counts](context_lengths.json) · [Pinned encoder snapshots](encoders.json) · [Per-label scores](modernbert/rollout_metrics.json)

![Rollout scores across horizons](comparison_all.png)

![Scores on changed-label starts](comparison_changed.png)

The ModernBERT snapshot was `answerdotai/ModernBERT-base@8949b909ec900327062f0ebf497f51aef5e6f0c8`. Prepare a default world-model run with `--backbone <snapshot>` and `--initial-checkpoint runs/pooled_b64_6k/checkpoints/step_000000.pt`, then run the [training and probe commands](../../../../../data/README.md). Regenerate the comparison with

```bash
python scripts/compare_rollout_probes.py --pooled runs/rollout_probes_b64_6k \
    --modernbert runs/rollout_probes_modernbert_b64_6k \
    --out results/alfworld/text-jepa/heldout_rollout_probes
```
