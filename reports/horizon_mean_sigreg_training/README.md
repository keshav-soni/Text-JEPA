# Horizon-averaged SIGReg training

Completed and independently verified: 1,000 updates / 64,000 windows, expanded ALFWorld training corpus, batch 64, SIGReg weight 50, peak LR 1e-3, seed 42, unchanged warmup/cosine schedule. SIGReg averages encoded horizons 0–3; prediction targets remain detached. No held-out split or batch multiplier. Production job 23814054 resumed the successful 10-update interactive preflight checkpoint.

Final training-pool prediction/identity: **0.3270**, versus **0.2572** for the prior initial-state-only run on identical sampled training windows. Mean latent std **1.0143**, effective rank **40.67**, action-scrambling penalty **205.55%**. This one-seed training diagnostic does not show an improvement from horizon averaging; learned target geometry differs.

[Study](study.json) · [Independent checks](../../results/archive/alfworld/text-jepa/expanded_corpus_1000_updates_horizon_mean_sigreg_50/independent_publication_verification.json) · [Original logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50).

All 1,011 CSV rows were checked against saved logs; the rendered plot was visually inspected. Source/dataset hashes, training-episode isolation, sampler, LR schedule and checkpoint were verified. Terminal notification delivery is recorded in the original run and archive. No additional training or probes were launched, and no commits were made.
