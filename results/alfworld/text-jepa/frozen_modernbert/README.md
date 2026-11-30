# Predicting the frozen ModernBERT token mean

At the trained horizon of three environment steps, the frozen token mean improved location exact-set accuracy by 12.7 percentage points and location macro F1 by 15.7 points over the learned observation head. Holding accuracy was effectively tied. At ten steps, the location gains persisted and holding accuracy was 4.4 points lower.

For probes of the observed history alone, see the [direct current-state results](direct_current_state/README.md). The [learned head with SIGReg](../modernbert_sigreg/README.md) uses the same frozen ModernBERT backbone. The [decoder report](../decoder_tasks/README.md) evaluates what Qwen can recover from the frozen mean.

## Held-out open-loop rollouts

Each cell gives the learned 64-dimensional state followed by the fixed 768-dimensional mean, in percent. Step zero reads the observed history. Subsequent steps use the recorded actions to roll the predictor forward without seeing future observations.

| Steps ahead | Eligible starts | Games | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 97.8 / 98.8 | 58.2 / 82.8 | 51.1 / 76.1 |
| 1 | 5,451 | 351 | 97.6 / 98.6 | 53.2 / 75.8 | 48.9 / 70.2 |
| 3 | 4,341 | 351 | 97.6 / 97.5 | 56.5 / 69.2 | 45.9 / 61.6 |
| 5 | 3,241 | 316 | 97.3 / 96.2 | 54.0 / 63.3 | 42.6 / 55.9 |
| 10 | 1,464 | 153 | 96.4 / 92.0 | 44.9 / 57.0 | 36.3 / 48.3 |

At three steps, a paired bootstrap over held-out games gave 95% intervals of +10.5 to +15.0 points for the exact-set gain and +12.9 to +18.4 for the macro F1 gain. The holding difference was −0.1 points (−1.5 to +1.8). At ten steps, the holding interval was −7.9 to +0.3 points. The intervals use 2,000 game-level resamples and cover variation across games for this single training seed.

The fixed mean already gives the probe a stronger starting representation. The dynamics also contributes. On the same 4,341 three-step starts, carrying the initial mean forward gave 25.8% location exact-set accuracy, the action-conditioned forecast gave 69.2%, and directly encoding the observed endpoint gave 78.1%. On the 3,103 starts where the location label changed, the forecast scored 60.5% versus 50.4% for the learned-state forecast and 1.0% for fixed-mean persistence.

## Experiment

![Text-JEPA architecture showing the shared frozen ModernBERT encoder, masked-mean history state, learned action head, residual rollout and three-step training loss.](architecture.svg)

Each observation state is the arithmetic mean of the frozen final-layer ModernBERT token vectors over the full observed history, including special tokens and excluding padding. The predictor starts from this 768-dimensional vector and minimizes the sum of the three per-step mean squared errors against future vectors in the same space. SIGReg on fixed target vectors cannot update the dynamics, so this variant uses prediction loss alone. The action encoder retains learned attention pooling and a 64-dimensional output.

Both runs used seed 42, batch 64, 6,000 updates, the same AdamW schedule with peak LR 0.001, and identical training windows in every minibatch. They shared the pretrained snapshot, tokenized histories, game split and initial action-head weights. The fixed mean requires a wider predictor input and output. Its predictor has 1,083,136 parameters versus 361,536 for the learned-state predictor. Total trainable parameters are 1,939,008 versus 2,073,280 because the fixed mean has no observation-head parameters. The comparison measures the complete variant, including the wider linear readout and removal of target regularization.

The affine probes use 52,773 fitting states from training games. Scores use 6,006 held-out states from 351 games and exclude starts with insufficient remaining steps at each horizon. All 58,779 observation vectors and the fitted readout coefficients at updates 0, 2,000, 4,000 and 6,000 matched the earlier direct frozen-mean baseline exactly. Three-step location exact-set accuracy for the fixed-mean predictor rose from 15.3% at initialization to 58.8%, 65.7% and 69.2%. Training took 5 min 59 s from data ready to completion, including frozen-feature caching. Probe fitting and rollout scoring ran separately.

[All checkpoints, horizons and persistence controls](comparison.csv) · [Paired game intervals](paired_game_intervals.csv) · [All-start curves](comparison_all.png) · [Changed-label curves](comparison_changed.png) · [Per-label metrics and counts](fixed_mean/rollout_metrics.json) · [Model identities](models.json) · [Run provenance](fixed_mean/provenance.json)

To reproduce the variant, prepare the standard portable world-model run with `--fixed-mean-state`, the pinned ModernBERT snapshot and `--initial-checkpoint runs/modernbert_b64_6k/checkpoints/step_000000.pt`. Run the generated training command and the standard portable probes command. Publish the paired comparison from the repository root with

```bash
source env-train.sh
python scripts/compare_rollout_probes.py \
    --pooled runs/rollout_probes_modernbert_b64_6k \
    --fixed-mean runs/rollout_probes_modernbert_fixed_mean_b64_6k \
    --out results/alfworld/text-jepa
```
