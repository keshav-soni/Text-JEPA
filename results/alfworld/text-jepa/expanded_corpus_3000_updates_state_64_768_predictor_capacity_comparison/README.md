# State and predictor capacity comparison

Completed full training on the expanded official ALFWorld training corpus: 5,567 trajectories / 42,078 K=3 windows. Both runs use batch 64, peak LR 1e-3, SIGReg weight 50, seed 42, 3,000 updates and 192,000 processed windows. The completed 64-dimensional baseline is reused; its artifacts and checkpoints are preserved.

Frozen RoBERTa-base, learned attention pooling, 1,024-wide observation BatchNorm/GELU and action LayerNorm/GELU heads. The new observation output is 768-dimensional; actions remain 64-dimensional. Residual predictor: baseline 128→512→512→64; new 832→1024→1024→768. The new trainable count is 5,123,136 versus 2,073,280 (2.47×); frozen RoBERTa is unchanged.

AdamW, weight decay .01, clipping 1.0, 300-update linear warmup then cosine decay; FP32, history budget 510 (512 including special tokens), action budget 32. Prediction MSE averages over latent dimensions and sums horizons 1–3. Targets are detached, with no EMA. SIGReg averages initial/future-horizon discrepancies, with 1,024 projections and 17 knots, no batch multiplier. Original split, sampling, schedule and data hashes match. No held-out split or supervised probe fitting.

![Capacity comparison](convergence.png)

[All step and checkpoint metrics](metrics.csv). Curves are unsmoothed and use equal processed-window exposure; optimizer-step counts remain in the CSV. SIGReg panels show unweighted discrepancy, and raw/weighted SIGReg and total objectives are retained separately.

| Architecture | Trainable parameters | Probe prediction MSE | Prediction / identity ↓ | Latent std | Effective rank | Scrambling penalty | Median step (s) | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| State 64 · predictor 512 | 2,073,280 | 0.32063 | 0.29114 | 1.0233 | 46.94 | 248.38% | 1.819 | 1.908 |
| State 768 · predictor 1024 | 5,123,136 | 0.29356 | 0.27395 | 1.0180 | 44.71 | 283.94% | 1.801 | 1.957 |

These are single-seed training diagnostics, not held-out performance. The fixed 64-window centered effective-rank diagnostic has ceiling 63 for both architectures; it cannot establish full 768-dimensional rank. Learned target geometry changes with architecture, so lower latent MSE alone does not establish a better state representation. Changing state size and predictor width together does not isolate their individual effects; no new best architecture is selected from these diagnostics alone. Timing depends on the recorded GPU and includes different allocation/resume segments; cumulative timing excludes startup and diagnostic probes. No missing measurements are inferred.

- [New run, config, raw logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50)
- [New candidate report](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/README.md)
- [Reused baseline run](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50)
- [Reused baseline report](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/README.md)
- [Verification and provenance](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/verification.json)

## Final interpretation and independent verification

At 3,000 updates / 192,000 processed windows, the 768-dimensional model has training-pool prediction MSE **0.29356** versus **0.32063** for the reused baseline (8.4% lower), and prediction/identity **0.27395** versus **0.29114** (5.9% lower). Action scrambling increases prediction error by **283.94%** versus **248.38%**, showing action sensitivity on the fixed training diagnostic.

The representation diagnostics do not improve uniformly: initial-state effective rank is **44.71** versus **46.94**, and evaluation-mode SIGReg discrepancy is **0.04317** versus **0.03856**. Mean per-dimension probe standard deviation is **1.0180** versus **1.0233**. Finite losses, spread near one and nontrivial rank show no complete collapse on these measured states, but do not establish full 768-dimensional rank. These are training-only, single-seed measurements in different learned target geometries; they do not establish better semantic state information or held-out performance. No new preferred architecture is selected from these diagnostics alone.

[Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/independent_publication_verification.json) checks every CSV field against the raw logs: 3,031 candidate rows, 6,062 comparison rows and 236,712 numeric field comparisons. Every sampled-window hash and learning rate was checked; source/data and checkpoint hashes match. Both figures reproduced pixel-for-pixel from the saved CSVs and were visually inspected. [Detailed analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/analysis.json). Job 23912407 completed with Slurm exit **0:0**; its terminal notification was delivered to the originating session. No training rerun, supervised readout fitting or commit was performed.
