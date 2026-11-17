# State dimension and predictor capacity

How do the 64-dimensional state / 512-wide predictor and 768-dimensional state / 1,024-wide predictor compare?

## Start here

- [Comparison](comparison/README.md)

State dimension and predictor width change together. The comparison tests the combined capacity change, not an isolated effect of state dimension.

## Individual runs

- [state 768 predictor 1024](runs/state_768_predictor_1024/README.md)

## Shared references

- [64-dimensional reference (stored once)](../sigreg_sweep_expanded_corpus_horizon_mean/runs/updates_3000_weight_50/README.md)

## Original experiment identities

The original run and archive names are preserved below. Archive records are historical evidence and have not been rewritten.

| Original experiment ID | Report |
| --- | --- |
| `expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison` | [comparison](comparison/README.md) |
| `expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50` | [runs/state_768_predictor_1024](runs/state_768_predictor_1024/README.md) |

[All studies](../README.md)
