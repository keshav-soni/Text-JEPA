# Text-JEPA: 1,000-update SIGReg comparison

Completed full-corpus training: batch 64, peak LR 1e-3, SIGReg weights 1.0, 10.0, seed 42. Each candidate sees 64,000 training windows over 1,000 updates, shuffling all 18,042 real ALFWorld K=3 windows in each epoch and dropping the final incomplete batch. All 3,553 trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

| SIGReg weight | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.6561 | 1.1131 | 21.88 | 74.48% |
| 10 | 0.4106 | 1.0201 | 33.52 | 156.94% |

- [Job 23608632: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1)
- [Job 23608700: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10)


**Recommended next setting: SIGReg weight 10**, with batch 64 and peak LR 1e-3. It has a lower prediction/identity ratio at all ten post-initialization probes, stronger action dependence on the scrambling diagnostic, and substantially higher effective rank. Final prediction error is **58.9% below identity** versus **34.4%** for weight 1; latent std stays close to one in both. Neither run shows variance collapse. Effective rank remains below 64, so the coordinates are still correlated.

These are single-seed, fixed 64-window training-pool diagnostics. Learned target geometry differs, so the identity ratio reduces but does not remove representation confounding; action scrambling is a sensitivity check, not evidence of downstream task success. Training-batch loss and fixed evaluation-mode probe loss differ (weight 1: 0.144/0.591; weight 10: 0.142/0.368), with different examples and BatchNorm mode. No held-out evaluation was introduced. Different GPU types are an additional experimental difference; their timings do not isolate the cost of SIGReg weight. No additional training was launched.

| SIGReg weight | GPU | Median compute / update | Compute + collation / update | Peak allocated / reserved |
| --- | --- | ---: | ---: | ---: |
| 1 | A100 | 1.431 s | 1.602 s | 1.715 / 3.859 GiB |
| 10 | A40 | 1.767 s | 1.939 s | 1.708 / 3.859 GiB |

Both runs completed 1,000 updates without OOMs or nonfinite values. Each processed 64,000 windows and covered all 18,042 unique windows from 3,553 official training episodes. All 1,000 batch-index hashes match between candidates, training IDs have zero overlap with valid-seen/unseen, and the dataset retains 66 real no-op transitions. Each candidate CSV has 1,000 training rows plus 11 probes; the comparison contains their exact union, 2,022 rows. Raw SIGReg contains no batch multiplier, and the plotted discrepancy excludes the loss weight. The comparison uses processed-window exposure; the CSV retains optimizer updates. Its prediction/identity axis uses a labeled logarithmic scale to retain the initialization point.

- [Weight 1 curves, metrics and checkpoints](../full_corpus_1000_updates_sigreg_1/README.md)
- [Weight 10 curves, metrics and checkpoints](../full_corpus_1000_updates_sigreg_10/README.md)
- [Study analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/analysis.json)
- [Independent comparison verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/full_corpus_1000_updates_sigreg_comparison/verification.json)


The user requested that weight 1 be hidden from the comparison figure. The plot now displays weight 10 only; weight-1 metrics, checkpoint links, and all results remain preserved. New weight-25/50 experiments will be compared with the existing weight-10 run in a separate experiment.
