# Text-JEPA: 1,000 updates, SIGReg weight 10

Completed full-corpus training: batch 64, peak LR 1e-3, SIGReg weights 10.0, seed 42. Each candidate sees 64,000 training windows over 1,000 updates, shuffling all 18,042 real ALFWorld K=3 windows in each epoch and dropping the final incomplete batch. All 3,553 trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

| SIGReg weight | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: |
| 10 | 0.4106 | 1.0201 | 33.52 | 156.94% |

- [Job 23608700: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10)


Independent verification checked all 1,000 batch-index hashes, the learning-rate schedule, final optimizer/checkpoint state, and every exported training/probe value. The run processed 64,000 windows covering all 18,042 unique windows, with zero validation/test overlap and no OOMs/nonfinite values. Final training-pool prediction is **58.9% below identity**; action scrambling raises error **156.9%**. Probe latent std is **1.020**, minimum std **0.733**, effective rank **33.52/64**. The training-batch/probe prediction losses are 0.142/0.368; they use different examples and BatchNorm mode. These measurements do not establish held-out generalization.

Median compute is **1.767 s/update**, compute plus collation **1.939 s/update**, peak allocated/reserved GPU memory **1.708/3.859 GiB**, on A40.

[Completed two-weight comparison](../full_corpus_1000_updates_sigreg_comparison/README.md) · [Analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10/analysis.json) · [Verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10/verification.json) · [Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10/checkpoints/latest.pt)
