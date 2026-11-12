# Text-JEPA: horizon-averaged SIGReg, weight 50

Completed full-corpus training: batches 64, peak LR 1e-3, SIGReg weights 50.0, seed 42. Exposure: batch 64: 1,000 updates / 64,000 windows. Corpus per supplied run: 42,078 windows / 5,567 trajectories. Candidates shuffle all real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

SIGReg independently matches the batch at each of the four encoded observation positions (initial plus horizons 1–3), then averages the discrepancies. Future encodings receive SIGReg gradients; prediction targets remain detached. Training latent diagnostics average within-horizon statistics across those four positions; probe spread/effective rank retain the initial-state diagnostic scope.

![Loss curves](convergence.png)

The convergence figure includes the recorded training-pool effective-rank and prediction/identity probe curves. Markers show initialization and every 100 optimizer updates on the same 64 training windows in evaluation mode. Effective rank increases from **23.01** at initialization to **40.67** at update 1,000 (**40.70** at update 900). This is the entropy-based effective rank of centered **initial-state** embeddings, using normalized singular values; it is not the integer matrix rank or a per-horizon rank measurement. The figure joins recorded probes without smoothing; the CSV retains all 11 probe values.

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 64 | 1,000 | 64,000 | 0.3270 | 1.0143 | 40.67 | 205.55% |

- [Job 23814054: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50)

## Interpretation and comparison with initial-state SIGReg

The objective and SIGReg discrepancy fall rapidly during the first part of training, while prediction MSE declines more gradually after latent scale expands. During updates 901–1,000, mean prediction loss is **0.188453** and mean horizon-averaged unweighted SIGReg discrepancy is **0.011727**. Final-batch prediction/SIGReg values are **0.166275 / 0.010846**. These are training measurements, distinct from evaluation-mode training-pool probes.

There is no obvious variance collapse in the recorded diagnostics: the final initial-state probe has mean latent std **1.0143**, minimum std **0.6388** and effective rank **40.67**. Its prediction/identity ratio **0.3270** means prediction MSE is 67.3% below the identity baseline. Scrambling actions raises prediction error by **205.55%**, indicating action dependence on these training-pool samples. Gaussianity and these diagnostics do not establish semantic state recovery or task success.

The reference is the [previous initial-state-only, expanded-corpus SIGReg-50 run](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_1000_updates_sigreg_50/README.md). Independent verification confirms identical dataset hashes, training recipe apart from SIGReg scope, sampled probe windows, model/data implementation and initial prediction/representation diagnostics.

| Final training-pool diagnostic | Initial-state SIGReg reference | Mean over encoded horizons 0–3 |
| --- | ---: | ---: |
| Prediction / identity ↓ | 0.2572 | 0.3270 |
| Mean latent std | 0.9733 | 1.0143 |
| Minimum latent std | 0.7553 | 0.6388 |
| Effective rank | 40.18 | 40.67 |
| Action-scrambling error increase | 281.99% | 205.55% |

Horizon averaging does **not show improved prediction/identity** in this run. Both ratios use the same fixed 64 training windows, but learned target geometry differs; this single-seed diagnostic is not a held-out generalization comparison. Raw SIGReg discrepancies and total objectives also have different horizon scopes across the runs and must not be ranked as the same metric. Training latent diagnostics average horizons in the new run; the reference uses initial states only. The table uses initial-state probe representation diagnostics in both runs.

Both runs process 64,000 windows from the 42,078-window training pool, about **1.521 exposure passes**. The new run used an A40: median compute+collation **1.972 s/update**, peak allocated memory **1.907 GiB** (reference **1.717 GiB**). All 1,000 training records are finite. The interactive preflight checkpoint was resumed for production; it was not restarted.

[Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50/checkpoints/latest.pt) · [Detailed analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50/analysis.json) · [Checkpoint verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50/checkpoint_verification.json) · [Independent CSV/publication checks](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_1000_updates_horizon_mean_sigreg_50/independent_publication_verification.json) · [Verification script](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_horizon_mean_sigreg_50/verify_publication_independent.py).


## Matched state probes

[Current-state and next-state SIGReg-50 probe comparison](probes/README.md) · [Probe figure](probes/convergence.png) · [Probe metrics](probes/metrics.csv). Compare horizon-averaged SIGReg with both existing weight-50 baselines, preserving these training results.
