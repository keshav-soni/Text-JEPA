# BabyAI decoder tasks

LLM-decoder evaluation on BabyAI-Text latents, mirroring `data/decoder_tasks/alfworld/`.

World model stays frozen. A projection maps each Text-JEPA latent (64-d) to one soft token for frozen Qwen3-4B. Train on **current** states; evaluate on current and predicted futures.

## Tasks

| Task | Answer |
|---|---|
| Observation reconstruction | Full observation string |
| `holding` | Held object or `none` |
| `holding_correct` | `yes` / `no` |
| `dist_to_target` | Manhattan distance (integer string) |
| `inverse` | Command between two consecutive states |

## Pipeline

```bash
python scripts/prepare_babyai_decoder_tasks.py
python scripts/encode_babyai_decoder_states.py \
  --world-model runs/babyai_world_model_v3 \
  --checkpoint runs/babyai_world_model_v3/checkpoints/step_006000.pt \
  --views runs/babyai_decoder_views \
  --baseline runs/babyai_decoder_baseline
python scripts/train_babyai_mixed_decoder.py --steps 3000 --full-reconstruction \
  --run runs/babyai_mixed_decoder_3k
python scripts/infer_decoder_tasks.py \
  --data data/decoder_tasks/babyai \
  --views runs/babyai_decoder_views \
  --decoder runs/babyai_mixed_decoder_3k \
  --split test \
  --out runs/babyai_mixed_decoder_3k/test_predictions.jsonl
python scripts/score_babyai_decoder_tasks.py \
  --predictions runs/babyai_mixed_decoder_3k/test_predictions.jsonl \
  --out results/babyai/text-jepa/decoder_tasks/test_scores_3k.json
python scripts/evaluate_babyai_decoder_rollouts.py \
  --decoder runs/babyai_mixed_decoder_3k \
  --out results/babyai/text-jepa/decoder_tasks/heldout_rollouts_3k
```
