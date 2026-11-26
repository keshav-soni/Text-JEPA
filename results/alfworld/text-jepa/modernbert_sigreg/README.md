# ModernBERT with a learned observation head and SIGReg

The ModernBERT-base backbone was frozen. Training updated the 64-dimensional observation head, action head and dynamics predictor with pooled SIGReg weight 50, batch 64 and 6,000 updates (seed 42). The [frozen-mean model](../frozen_modernbert/README.md) uses the same backbone, training windows and game split.

At the three-step training horizon, this run had the highest location exact-set accuracy among the compared trained-head variants. Holding accuracy was 0.5 percentage points below the highest observed score, and location macro F1 was 3.4 points below its highest. These comparisons use one training seed.

| Steps ahead | Starts | Games | Holding accuracy | Location exact-set accuracy | Location macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6,006 | 351 | 97.8% | 58.2% | 51.1% |
| 3 | 4,341 | 351 | 97.6% | 56.5% | 45.9% |
| 10 | 1,464 | 153 | 96.4% | 44.9% | 36.3% |

Step zero reads the observed history. At later steps, the predictor receives only the recorded actions after that history. Holding measures whether the agent carries anything. Location exact-set accuracy requires every co-located receptacle type to match, and location macro F1 weights each type equally.

[All checkpoints and horizons](rollout_metrics.csv) · [Per-label scores](rollout_metrics.json) · [Rollout curves](rollout_all.png) · [Curves where the label changed](rollout_changed.png) · [Configuration and checkpoint hashes](provenance.json)
