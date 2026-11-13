# Text-JEPA: 3,000 updates with horizon-averaged SIGReg 50

Completed full-corpus training: batches 64, peak LR 1e-3, SIGReg weights 50.0, seed 42. Exposure: batch 64: 3,000 updates / 192,000 windows. Corpus per supplied run: 42,078 windows / 5,567 trajectories. Candidates shuffle all real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 300-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

SIGReg independently matches the batch at each of the four encoded observation positions (initial plus horizons 1–3), then averages the discrepancies. Future encodings receive SIGReg gradients; prediction targets remain detached. Training latent diagnostics average within-horizon statistics across those four positions; probe spread/effective rank retain the initial-state diagnostic scope.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 64 | 3,000 | 192,000 | 0.2911 | 1.0233 | 46.94 | 248.38% |

- [Job 23833398: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50)

## Interpretation and comparison with the 1,000-update run

All **3,000 updates / 192,000 windows** completed with finite training measurements. This is about **4.563 exposure passes** over the 42,078-window expanded corpus, versus **1.521** for the earlier 1,000-update run. The new run started from the same seed-42 initialization; the successful 10-update GPU preflight checkpoint was resumed for production.

The last 100 updates average **0.160114 prediction loss**, **0.009875 unweighted SIGReg discrepancy** and **0.653872 total objective**. The weighted SIGReg contribution is about **0.493758**. Final-batch prediction/SIGReg are **0.152996 / 0.009873**. These are training measurements, distinct from the evaluation-mode training-pool diagnostics below. The convergence plot retains all unsmoothed batch measurements and all 31 recorded probe checkpoints, including initialization.

| Final fixed-training-pool diagnostic | 1,000-update run | 3,000-update run |
| --- | ---: | ---: |
| Processed windows | 64,000 | 192,000 |
| Prediction / identity ↓ | 0.3270 | 0.2911 |
| Prediction MSE sum | 0.4247 | 0.3206 |
| Mean latent std | 1.0143 | 1.0233 |
| Minimum latent std | 0.6388 | 0.7649 |
| Effective rank | 40.67 | 46.94 |
| Action-scrambling error increase | 205.55% | 248.38% |

The final prediction/identity ratio is **10.97% lower** and the representation has higher measured effective rank. Final prediction MSE is **70.89% below** the identity baseline, while scrambling actions raises error by **248.38%**, indicating action dependence on these samples. The recorded spread and rank show no obvious variance collapse. Effective rank is computed from normalized singular values of centered initial-state embeddings on the same 64 fixed training-pool windows in evaluation mode; it does not directly measure semantic state recovery.

**Limits of the comparison.** The fixed probe windows, data hashes, initial diagnostics, model, losses, optimizer, seed and input recipe match the [completed 1,000-update run](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_1000_updates_horizon_mean_sigreg_50/README.md). The 10% warmup/cosine rule is stretched from 100/1,000 to 300/3,000 updates, so this compares fresh runs with different training budgets and proportionally different LR schedules. It is not a continuation of the old checkpoint or an isolated effect of extra updates under an identical LR trace. Learned target geometry differs across runs; a lower MSE or ratio alone does not establish better held-out generalization, semantic readouts or task success. Supervised holding/location readouts are now reported separately in the linked probe comparison; the diagnostics in this training report remain training-pool measurements.

On A40, median compute+collation was **2.012 s/update**, with peak allocated memory **1.908 GiB**. The final checkpoint preserves heads/predictor, optimizer, scheduler at update 3,000 and RNG states. Source/data hashes, training-episode isolation, every sampler hash and applied LR, CSV scores and the rendered plot were independently checked.

[Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50/checkpoints/latest.pt) · [Detailed analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50/analysis.json) · [Checkpoint verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50/checkpoint_verification.json) · [Independent publication checks](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/independent_publication_verification.json) · [Verification script](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50/verify_publication_independent.py).


## Matched state probes

[Current-state and next-state SIGReg-50 probe comparison](probes/README.md) · [Probe figure](probes/convergence.png) · [Probe metrics](probes/metrics.csv). Compare horizon-averaged SIGReg with both existing weight-50 baselines, preserving these training results.
