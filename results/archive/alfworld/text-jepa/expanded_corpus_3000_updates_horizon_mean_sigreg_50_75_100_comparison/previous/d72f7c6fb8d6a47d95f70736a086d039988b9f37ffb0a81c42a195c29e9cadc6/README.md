# Text-JEPA: 3,000-update SIGReg training

Completed full-corpus training: batches 64, peak LR 1e-3, SIGReg weights 50.0, 75.0, 100.0, seed 42. Exposure: batch 64: 3,000 updates / 192,000 windows; batch 64: 3,000 updates / 192,000 windows; batch 64: 3,000 updates / 192,000 windows. Corpus per supplied run: 42,078 windows / 5,567 trajectories; 42,078 windows / 5,567 trajectories; 42,078 windows / 5,567 trajectories. Candidates shuffle all real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 300-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

SIGReg independently matches the batch at each of the four encoded observation positions (initial plus horizons 1–3), then averages the discrepancies. Future encodings receive SIGReg gradients; prediction targets remain detached. Training latent diagnostics average within-horizon statistics across those four positions; probe spread/effective rank retain the initial-state diagnostic scope.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure displays SIGReg weights 50, 75, 100. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 64 | 3,000 | 192,000 | 0.2911 | 1.0233 | 46.94 | 248.38% |
| 75 | 64 | 3,000 | 192,000 | 0.2910 | 1.0211 | 47.80 | 257.13% |
| 100 | 64 | 3,000 | 192,000 | 0.3002 | 1.0138 | 48.32 | 243.06% |

- [Job 23833398: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50)
- [Job 23847523: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_75)
- [Job 23847546: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100)


## Comparison and selection scope

The completed weight-50 reference is reused. New weights 75 and 100 each use the same expanded corpus, seed 42, batch 64, peak LR 1e-3, 300-update warmup/cosine schedule, 3,000 updates and 192,000 processed windows. SIGReg averages encoded horizons 0–3, with no batch multiplier. Training diagnostics share the same fixed 64 windows.

Different SIGReg weights define different total objectives; a lower total is not a common model-quality score. Assess prediction/identity together with latent spread, effective rank, and action sensitivity. This training-only, single-seed comparison does not select a new weight for semantic state readout quality: supervised probes for weights 75 and 100 have not been run. Preserve all candidates; no winning weight is declared from total loss alone.
