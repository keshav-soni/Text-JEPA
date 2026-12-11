# ALFWorld projector trained on masked inverse-action pairs

One fresh projection was trained for 3,000 updates on observed states with frozen ModernBERT and Qwen3-4B. Each inverse example used the history through the predecessor observation and the history through the successor observation with the intervening command omitted. Earlier actions and the resulting feedback were retained. Only inverse examples use the masked successor features. The other training tasks use ordinary encoded histories. Each task family contributed 64,000 draws. The seed, optimizer, schedule, example order, task mix and evaluation split match the original experiment.

## Held-out evaluation

All answers were regenerated with the new projector on the same 140 official valid_seen games and the same 29,394 eligible task windows. Figure 2 uses the encoded endpoint alone for the final inverse-action panel. Its horizon indexes the eligible endpoint subset. At a fixed endpoint the observed pair is identical across eligible horizons. Positive-horizon auxiliary inverse rollouts use the recorded actions on earlier steps and a zero action vector on the last step. The persistence control repeats the starting latent. At horizon zero all three inverse conditions receive the same observed masked pair.

| Task at horizon 3 | Windows | Rollout | Encoded endpoint | Persistence |
|---|---:|---:|---:|---:|
| Observation reconstruction, word F1 | 672 | 67.6% | 77.2% | 21.2% |
| Agent location | 672 | 71.1% | 69.3% | 8.5% |
| Held object | 672 | 55.4% | 56.0% | 20.5% |
| Previous command validity | 672 | 87.8% | 93.0% | 83.6% |
| Object location | 672 | 55.4% | 52.8% | 36.0% |
| Inverse action, full command | 672 | 10.0% | 53.9% | 2.4% |

At three actions, retraining changed masked encoded-endpoint inverse accuracy from 48.2% to 53.9%. The paired change was +5.7 percentage points (95% interval +2.7 to +8.7, 2,000 paired resamples of games). Only five games contribute at horizon ten.

[Scores across all horizons](metrics.csv) · [Raw predictions](predictions.jsonl.gz) · [Paired inverse comparison](paired_inverse.csv) · [Training summary](training_summary.json) · [Provenance](provenance.json)

## Reproduction

From the Text-JEPA repository root, use the local training environment and saved benchmark assets.

```bash
source env-train.sh
export PYTHONPATH=.:scripts HF_HUB_OFFLINE=1
run=runs/alfworld_masked_projector_3k
python scripts/prepare_alfworld_masked_inverse_views.py --out "$run/views"
python scripts/train_mixed_decoder.py --steps 3000 --full-reconstruction --masked-inverse-views "$run/views" --run "$run"
python scripts/evaluate_alfworld_masked_projector.py --run "$run" --masked-views "$run/views" --out results/alfworld/text-jepa/decoder_tasks/masked_inverse_training
```
