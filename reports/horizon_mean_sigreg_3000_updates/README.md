# Three-times-longer horizon-averaged SIGReg training

Completed and independently verified: 3,000 updates / 192,000 windows, batch 64, SIGReg weight 50, peak LR 1e-3, seed 42, same expanded corpus and scientific model/loss/data implementation. Fresh initialization with the same 10% warmup rule (300 updates), cosine decay through update 3,000, and production resumed from the new interactive preflight checkpoint. Original 1,000-update artifacts remain preserved.

Final fixed-training-pool prediction/identity **0.2911** versus **0.3270** for the 1,000-update run, effective rank **46.94** versus **40.67**, latent std **1.0233**, action-scrambling penalty **248.38%**. This compares both longer exposure and a proportionally stretched LR schedule; learned target geometry differs. These are training diagnostics, not held-out generalization or supervised semantic-readout scores. Supervised state probes were subsequently completed and are linked below.

[Results and interpretation](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/README.md) · [Convergence plot](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/convergence.png) · [Metrics CSV](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/metrics.csv) · [Study](study.json) · [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/independent_publication_verification.json) · [Checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50/checkpoints/latest.pt).

Verified all 3,031 CSV rows against source logs, every sampler hash and applied LR, source/data hashes, training-episode isolation and checkpoint digest. Reproduced the published plot pixel-for-pixel, checked all 31 rank points and visually inspected the image. Persistent monitoring continued through export; terminal notification delivery is recorded. No commits or additional experiments.


[Subsequent current-state and next-state probe results](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/probes/README.md).
