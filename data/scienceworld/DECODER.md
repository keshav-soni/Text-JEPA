# ScienceWorld decoder

Each observed history becomes one frozen ModernBERT mean vector. A small
projection maps it to one input token for frozen Qwen3-4B. Inverse dynamics
uses two state tokens, in temporal order.

| Task | Target |
|---|---|
| Reconstruction | The simulator's current observation |
| Room | The simulator room name |
| Holding | Yes if the inventory contains anything beyond the starting orange |
| Inverse dynamics | The recorded command between two consecutive states |

The second observed state includes the preceding command in its history, so
inverse accuracy can reflect retrieval of that command. The saved ScienceWorld
labels cover room and inventory. Command validity and named-object location
would need additional simulator annotations.

## Prepare and train

Use the Python 3.10 training environment and a CUDA GPU with bfloat16 support
for Qwen. Prepare the ScienceWorld world-model run directory first. Its
configuration supplies the data split and ModernBERT history budget, so the
decoder can train before the world-model optimizer runs.

```bash
python scripts/prepare_scienceworld_decoder.py \
    --run-dir runs/scienceworld_baseline --out runs/scienceworld_decoder_data
export QWEN_PATH="$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B', revision='1cfa9a7208912126459214e8b04321603b3df60c'))")"
python scripts/train_mixed_decoder.py \
    --data runs/scienceworld_decoder_data --views runs/scienceworld_decoder_data/views \
    --qwen "$QWEN_PATH" --run runs/scienceworld_mixed_decoder
```

The mixed trainer draws from reconstruction, state questions, and inverse
dynamics. The state questions split their share between room and holding.
Projection normalization uses only observed training states. The development
split supplies diagnostics.

## Evaluate

For a development check on observed states, run:

```bash
python scripts/infer_decoder_tasks.py \
    --data runs/scienceworld_decoder_data --views runs/scienceworld_decoder_data/views \
    --decoder runs/scienceworld_mixed_decoder --split dev --limit 16 \
    --max-new-tokens 384 --out runs/scienceworld_decoder_dev.jsonl
python scripts/score_scienceworld_decoder.py --data runs/scienceworld_decoder_data \
    --split dev --predictions runs/scienceworld_decoder_dev.jsonl \
    --out runs/scienceworld_decoder_dev_scores.json
```

Reconstruction uses exact match after trimming outer whitespace and word F1.
The short-answer scorer ignores case, whitespace variation, and trailing
periods. It also reports command verb match and recall for each holding answer.

For matched three-step evaluation, prepare another bundle with
`--checkpoint` pointing to the completed world-model checkpoint and
`--rollout-split test`. Use that bundle for inference with
`--rollout-method observed_endpoint`, `forecast`, and `unchanged_start`.
Keep the split, task selection, and generation settings fixed and use a
different output file for each method. Score those files with `--rollout`.
The three methods share the same questions and endpoint answers. For inverse
dynamics, the forecast uses the states after steps two and three. The
unchanged-start control uses the starting state twice.
