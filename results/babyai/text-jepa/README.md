# BabyAI-Text world models

## Frozen ModernBERT token mean

[Frozen-mean evaluation](frozen_modernbert/README.md) · [Forecasts through ten actions](frozen_modernbert/test_rollouts.png)

The frozen-encoder run uses the original 3,000 training and 500 test episodes, a 512-token context and 6,000 updates. The state is the 768-dimensional masked mean of ModernBERT-base. Only the action head and predictor train, using three-step prediction error.

The primary linear probes read heading relative to the episode start (same, right, opposite, left) and distance to the mission target (0–1, 2, 3, 4+ cells). Evaluation covers observed states and forecasts at every horizon from one through ten actions, with persistence and encoded-endpoint controls on the same windows. The distance analysis also fits a continuous readout and reports visibility slices.

To reproduce the run, set `TEXT_JEPA_BACKBONE` to the local ModernBERT-base snapshot, then run the following from the repository root in a fresh run directory.

```bash
source env-train.sh
run=runs/babyai_fixed_mean
python scripts/prepare_portable_training_babyai.py world-model --run-dir "$run"
python -u "$run/source/scripts/train_updates.py" --run-dir "$run" --max-seconds 2147483647
python -u scripts/run_babyai_probes.py --training-run "$run" --run-dir "${run}_probes"
python -u scripts/run_babyai_dist_slices.py --training-run "$run" --run-dir "${run}_dist_slices"
```

## Frozen Qwen3-4B decoder

The six-task projection reads the frozen-mean state. On 500 held-out episodes, three-step forecasts recovered relative heading on 48.9% of windows, compared with 24.5% from the unchanged start. Exact position of a previously seen, out-of-view landmark was correct on 0.6% of encoded current states in that subset. [Decoder results](decoder_tasks/README.md) · [Six-task forecast figure](decoder_tasks/heldout_rollouts_3k/scores_by_horizon.png)
