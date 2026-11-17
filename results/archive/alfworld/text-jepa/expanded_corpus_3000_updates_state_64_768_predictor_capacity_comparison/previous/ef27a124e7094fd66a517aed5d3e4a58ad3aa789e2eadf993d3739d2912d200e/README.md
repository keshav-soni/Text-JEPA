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
