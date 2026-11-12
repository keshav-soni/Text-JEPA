# Text-JEPA: 1,000 updates, batch 128, SIGReg weight 10

Completed full-corpus training: batches 128, peak LR 1e-3, SIGReg weights 10.0, seed 42. Exposure: batch 128: 1,000 updates / 128,000 windows. Candidates shuffle all 18,042 real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All 3,553 trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure; the batch-comparison figure includes both optimizer-update and processed-window views.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure displays SIGReg weights 10. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 128 | 1,000 | 128,000 | 0.3875 | 1.0397 | 35.13 | 176.13% |

- [Job 23609618: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_batch_64_128_20261106T182435Z/batch_128_sigreg_10)


The complete 1,000-update training budget includes the four interactive preflight updates and the remaining 996 production updates. Exit 75 from preflight job 23609509 was an intentional checkpoint stop. Production job 23609618 completed successfully with exit 0:0. The logged optimizer indices are exactly 0–999; no updates were restarted or counted twice.

Final fixed training-pool prediction is **61.25% below identity**, with **176.13%** higher error under action scrambling. Mean/min latent std are **1.040 / 0.736**, effective rank **35.13/64**. There is no evidence of variance collapse. Median compute plus collation is **3.804 s/update**, peak allocated/reserved memory **2.920 / 4.986 GiB**, on A40. There were no OOMs or nonfinite values.

This run processed 128,000 windows, twice the batch-64 run's exposure at the same update count. It does not establish an equal-data or held-out improvement. See the [separate batch comparison](../full_corpus_1000_updates_sigreg_10_batch_64_128_comparison/README.md) for both optimizer-update and processed-window views.

[Analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_batch_64_128_20261106T182435Z/batch_128_sigreg_10/analysis.json) · [Independent verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_batch_64_128_20261106T182435Z/batch_128_sigreg_10/verification.json) · [Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_batch_64_128_20261106T182435Z/batch_128_sigreg_10/checkpoints/latest.pt)
