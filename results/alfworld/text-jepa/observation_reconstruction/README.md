# Observation reconstruction

These experiments reconstruct the latest ALFWorld observation from a single projected state token supplied to frozen Qwen3-4B.

## Start here

- [Frozen ModernBERT token mean evaluated on held-out games](modernbert_mean_current_only/README.md)
- [Historical RoBERTa and world-model comparison](comparison/README.md)

The current-only frozen-RoBERTa adapter is compared with the existing world-model adapter trained on mixed current/future supervision. This is a descriptive comparison with different feature dimensions and current-state exposure, not a matched intervention.

## Individual runs

- [frozen roberta current only](runs/frozen_roberta_current_only/README.md)
- [world model current and future](runs/world_model_current_and_future/README.md)

## Original experiment identities

The original run and archive names are preserved below. Archive records are historical evidence and have not been rewritten.

| Original experiment ID | Report |
| --- | --- |
| `single_token_qwen3_4b_frozen_roberta_current_only_pilot` | [runs/frozen_roberta_current_only](runs/frozen_roberta_current_only/README.md) |
| `single_token_qwen3_4b_frozen_roberta_vs_wm_current_reconstruction` | [comparison](comparison/README.md) |
| `single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot` | [runs/world_model_current_and_future](runs/world_model_current_and_future/README.md) |

[All studies](../README.md)
