# Text-JEPA: 1,000 updates, SIGReg weight 1

Completed full-corpus training: batch 64, peak LR 1e-3, SIGReg weights 1.0, seed 42. Each candidate sees 64,000 training windows over 1,000 updates, shuffling all 18,042 real ALFWorld K=3 windows in each epoch and dropping the final incomplete batch. All 3,553 trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

| SIGReg weight | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.6561 | 1.1131 | 21.88 | 74.48% |

- [Job 23608632: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1)

Independent checks verified all 1,000 batch-index hashes, all 64,000 window exposures covering every one of the 18,042 windows, the complete learning-rate schedule, and the final optimizer/checkpoint state. No official validation/test overlap, OOMs, or nonfinite measurements.

Final training-pool prediction is **34.4% below identity**; action scrambling raises error **74.5%**. Probe latent std is **1.113**, minimum std **0.761**, effective rank **21.88/64**: no variance collapse, with correlated dimensions remaining. Median compute is **1.431 s/update**, compute plus collation **1.602 s/update**; peak allocated/reserved memory **1.715/3.859 GiB**.

The final training-batch prediction loss (0.144) differs from the fixed evaluation-mode probe (0.591); batch content and BatchNorm mode differ, so training curves alone do not establish inference quality. These are training-only diagnostics. The completed comparison favors weight 10; see the linked comparison below.

[Independent verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1/verification.json) · [Analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1/analysis.json) · [Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1/checkpoints/latest.pt)

[Completed two-weight comparison](../full_corpus_1000_updates_sigreg_comparison/README.md) · [Analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1/analysis.json) · [Verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1/verification.json) · [Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1/checkpoints/latest.pt)
