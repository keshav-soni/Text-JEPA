# Text-JEPA: 1,000 updates, SIGReg weight 50

Completed full-corpus training: batch 64, peak LR 1e-3, SIGReg weights 50.0, seed 42. Each candidate sees 64,000 training windows over 1,000 updates, shuffling all 18,042 real ALFWorld K=3 windows in each epoch and dropping the final incomplete batch. All 3,553 trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure displays SIGReg weights 50. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: |
| 50 | 0.2948 | 1.0144 | 41.76 | 212.95% |

- [Job 23609404: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50)


Final fixed training-pool probe: **70.5% below identity**, **213.0% action-scrambling penalty**, latent std **1.014**, minimum std **0.764**, effective rank **41.76/64**. No evidence of variance collapse. Raw prediction MSE is **0.356111**, with identity MSE **1.208106**; the target geometry differs across settings, so ratios do not remove every representation confound.

Median compute plus collation is **1.915 s/update** on A40, peak allocated/reserved memory **1.708/3.859 GiB**. All 1,000 updates, schedules, batch orders, source hashes, final checkpoints and exported CSV values were independently verified. No OOMs or nonfinite values; training-only IDs with no validation/test leakage.

[Completed 10/25/50 comparison](../full_corpus_1000_updates_sigreg_10_25_50_comparison/README.md) · [Analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50/analysis.json) · [Verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50/verification.json) · [Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50/checkpoints/latest.pt)
