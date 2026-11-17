# Horizon-mean SIGReg weight on the expanded corpus

How do SIGReg weights 50, 75, and 100 compare after 3,000 updates when regularization averages encoded horizons 0–3?

## Start here

- [Comparison](comparison/README.md)

The 1,000-update weight-50 run is a separate training run. Its learning-rate schedule differs from the 3,000-update runs; this layout does not create a matched training-duration experiment. Existing semantic probes remain attached to their parent training reports under `probes/`.

## Individual runs

- [updates 1000 weight 50](runs/updates_1000_weight_50/README.md)
- [updates 3000 weight 100](runs/updates_3000_weight_100/README.md)
- [updates 3000 weight 50](runs/updates_3000_weight_50/README.md)
- [updates 3000 weight 75](runs/updates_3000_weight_75/README.md)

## Original experiment identities

The original run and archive names are preserved below. Archive records are historical evidence and have not been rewritten.

| Original experiment ID | Report |
| --- | --- |
| `expanded_corpus_1000_updates_horizon_mean_sigreg_50` | [runs/updates_1000_weight_50](runs/updates_1000_weight_50/README.md) |
| `expanded_corpus_3000_updates_horizon_mean_sigreg_100` | [runs/updates_3000_weight_100](runs/updates_3000_weight_100/README.md) |
| `expanded_corpus_3000_updates_horizon_mean_sigreg_50` | [runs/updates_3000_weight_50](runs/updates_3000_weight_50/README.md) |
| `expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison` | [comparison](comparison/README.md) |
| `expanded_corpus_3000_updates_horizon_mean_sigreg_75` | [runs/updates_3000_weight_75](runs/updates_3000_weight_75/README.md) |

[All studies](../README.md)
