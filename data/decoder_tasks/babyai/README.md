# BabyAI decoder tasks

A shared projection converts one 768-dimensional frozen ModernBERT mean state into one Qwen3-4B input token. Inverse action uses two tokens from consecutive states. The projection trains on observed states from the original 3,000 training episodes. Development and test use 300 and 500 separate episodes.

| Task | Answer |
|---|---|
| Observation reconstruction | Full current observation from `frames.obs` |
| Front tile | `empty`, `wall`, or the object's color and type on the tile directly ahead |
| Last-sighting recency | Observations since the named landmark was last visible, binned as `now`, `1-3`, `4-7`, `8-15`, or `not seen` |
| Remembered landmark position | Last sighting's tile expressed as signed `right,forward` offsets from the **current** pose, or `not seen` |
| Relative heading | `same`, `right`, `opposite`, or `left` relative to episode start |
| Inverse action | Full command between two consecutive states |

The memory questions at each frame name the same landmark. The generator chooses uniformly among the recency bins available at that frame and then uniformly among eligible color–type names in that bin. It excludes names in the mission, names carried so far, and names observed at multiple world positions. Negatives include unseen names and sightings older than 15 steps. Each query uses only the episode prefix. A sighting refers to an object visible on the grid. The corpus records ground truth over the episode, while the encoder's 512-token budget can omit intermediate observations.

BabyAI-Text describes the immediate forward cell whenever occupied in these local levels. The generator parses the full egocentric offset so an object one tile left and one tile forward does not count as directly ahead.

## Reproduction

The released task files can be used directly. To regenerate, run `python scripts/prepare_babyai_decoder_tasks.py --out <empty-directory>`. For projection training, use the existing frozen-mean WM at update 6,000 and a local Qwen3-4B snapshot.

```bash
run=runs/babyai_mixed_decoder_3k
out=results/babyai/text-jepa/decoder_tasks
python scripts/encode_babyai_decoder_states.py --qwen "$QWEN_SNAPSHOT"
python scripts/train_babyai_mixed_decoder.py --steps 3000 --full-reconstruction
python scripts/infer_decoder_tasks.py \
  --data data/decoder_tasks/babyai --views runs/babyai_decoder_views \
  --decoder "$run" --split test --batch-size 96 --max-new-tokens 16 \
  --out "$run/test_predictions.jsonl"
python scripts/score_babyai_decoder_tasks.py \
  --predictions "$run/test_predictions.jsonl" --out "$out/test_scores_3k.json"
python scripts/evaluate_babyai_decoder_rollouts.py --decoder "$run" --batch-size 96
python scripts/score_babyai_decoder_rollouts.py --out "$out/heldout_rollouts_3k"
```

The encoder writes a fresh feature cache. Normalization uses training frames only. Each 64-example update gives 21 examples to each of reconstruction, state QA, and inverse action, with one rotating extra. State QA samples the four question types uniformly. Reconstruction cycles through all training frames before repeating. At horizons zero through ten, the rollout evaluator asks the same endpoint question of the encoded endpoint, the predicted state, and the unchanged start.
