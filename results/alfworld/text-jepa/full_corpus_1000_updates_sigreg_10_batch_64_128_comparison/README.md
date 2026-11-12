# Text-JEPA: SIGReg 10, batch 64 versus 128

Completed full-corpus training: batches 64, 128, peak LR 1e-3, SIGReg weights 10.0, seed 42. Exposure: batch 64: 1,000 updates / 64,000 windows; batch 128: 1,000 updates / 128,000 windows. Candidates shuffle all 18,042 real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All 3,553 trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure; the batch-comparison figure includes both optimizer-update and processed-window views.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure compares batches 64 and 128 at SIGReg weight 10. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 64 | 1,000 | 64,000 | 0.4106 | 1.0201 | 33.52 | 156.94% |
| 10 | 128 | 1,000 | 128,000 | 0.3875 | 1.0397 | 35.13 | 176.13% |

- [Job 23608700: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10)
- [Job 23609618: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_batch_64_128_20261106T182435Z/batch_128_sigreg_10)


**Batch 128 gives a modest final training-probe gain at approximately twice the training cost. Batch 64 remains the more economical default from this screen.** This is a single-seed, training-pool assessment, not held-out model selection. At 1,000 updates, prediction/identity is **0.41063 → 0.38751**, or **58.94% → 61.25%** below identity. Raw prediction MSE is **0.36822 → 0.35536**. Effective rank is **33.52 → 35.13/64**, action-scrambling penalty **156.94% → 176.13%**, latent std **1.020 → 1.040**, and minimum std **0.733 → 0.736**. Both preserve marginal variance; neither shows variance collapse.

At the common **64,000-window exposure**, batch 64 has 1,000 updates while batch 128 has 500. Prediction/identity is **0.41063 versus 0.42270**, raw prediction MSE **0.36822 versus 0.40988**, and effective rank **33.52 versus 32.71**. The larger batch's final gain therefore comes with an extra 64,000 window exposures and is not a demonstrated equal-data advantage. At equal windows, update counts, LR schedule phase and sampled epoch remainders differ; learned target geometry also changes. These comparisons do not isolate a causal batch-size effect or establish generalization.

| Batch | Updates | Window exposures | Median compute | Compute + collation | Peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 1,000 | 64,000 | 1.767 s | 1.939 s | 1.708 / 3.859 GiB |
| 128 | 1,000 | 128,000 | 3.467 s | 3.804 s | 2.920 / 4.986 GiB |

Both use A40, FP32, peak LR 1e-3, 100-update warmup followed by cosine decay, SIGReg weight 10 and **no batch multiplier or gradient accumulation**. Training SIGReg is estimated on different batch sizes; the common fixed-probe measurement uses two batches of 32 for both runs. Its raw SIGReg is **0.05835 versus 0.05885**, so the lower batch-128 training SIGReg curve alone does not establish improved probe distribution matching. Each run uses the same fixed 64 training windows for diagnostics. No OOMs or nonfinite measurements occurred.

Independent checks verified source and dataset hashes, official training-ID isolation, all 1,000 batch-index hashes per run, applied LR schedules, every exported training/probe value and the final checkpoint. Batch 128 resumed exactly once at update 4; the final observation BatchNorm counter is 4,000, consistent with four observation encodings per update and no repeated preflight updates. The final checkpoint is at step 1,000 with scheduler step 1,000 and LR zero. Both runs covered all 18,042 unique windows from 3,553 official training episodes, retaining 66 real no-op transitions. Each candidate CSV has 1,000 training rows plus 11 probes; the aggregate is their exact **2,022-row union**. No validation/test episodes or held-out split were introduced.

- [Batch 64 curves and checkpoint links](../full_corpus_1000_updates_sigreg_10/README.md)
- [Batch 128 curves and checkpoint links](../full_corpus_1000_updates_sigreg_10_batch_128/README.md)
- [Independent comparison verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_batch_64_128_comparison/verification.json)
- [Study analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_batch_64_128_20261106T182435Z/analysis.json)

This experiment is separate from the SIGReg-10/25/50 weight comparison. No additional training was submitted.
