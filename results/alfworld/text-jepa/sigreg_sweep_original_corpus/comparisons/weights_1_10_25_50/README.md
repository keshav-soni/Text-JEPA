# Text-JEPA: 1,000-update SIGReg comparison

Completed full-corpus training: batch 64, peak LR 1e-3, SIGReg weights 1.0, 10.0, 25.0, 50.0, seed 42. Each candidate sees 64,000 training windows over 1,000 updates, shuffling all 18,042 real ALFWorld K=3 windows in each epoch and dropping the final incomplete batch. All 3,553 trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 100-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure displays SIGReg weights 10, 25, 50. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.6561 | 1.1131 | 21.88 | 74.48% |
| 10 | 0.4106 | 1.0201 | 33.52 | 156.94% |
| 25 | 0.3343 | 1.0066 | 39.55 | 184.34% |
| 50 | 0.2948 | 1.0144 | 41.76 | 212.95% |

- [Job 23608632: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_1)
- [Job 23608700: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10)
- [Job 23609403: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_25)
- [Job 23609404: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50)


**Weight 50 is the strongest final training-probe candidate**, with weight 25 intermediate. This is a provisional recommendation for further study, not held-out model selection. Final raw prediction MSE changes only modestly: 0.36822 → 0.36650 → 0.35611 for weights 10/25/50, a **3.29%** decrease from 10 to 50. The identity baseline increases 0.89672 → 1.09646 → 1.20811, so the larger identity-error denominator contributes to the better normalized ratio. Learned target geometry differs; neither raw MSE nor the normalized ratio alone proves better dynamics. The supporting evidence is higher effective rank (33.52 → 39.55 → 41.76), lower raw SIGReg discrepancy, latent std near one, and greater action dependence under scrambling (156.9% → 184.3% → 213.0%). Weight 50 is not best at every early checkpoint. Neither new run shows variance collapse.

All three displayed candidates use the same 64-window training-pool probe, shuffled batch indices, seed 42, schedule and 64,000-window exposure over 1,000 updates. All used A40 GPUs. One seed and training-only diagnostics do not establish generalization or ALFWorld task success. Total objectives use different loss weights and cannot rank candidates directly. No additional experiments were submitted during completion handling.

| SIGReg weight | Median compute | Compute + collation | Peak allocated / reserved |
| --- | ---: | ---: | ---: |
| 10 | 1.767 s | 1.939 s | 1.708 / 3.859 GiB |
| 25 | 1.744 s | 1.914 s | 1.708 / 3.859 GiB |
| 50 | 1.746 s | 1.915 s | 1.708 / 3.859 GiB |

No OOMs or nonfinite values. Independent checks verified every source hash, all 1,000 batch-index hashes and the applied LR schedule for each candidate, final optimizer/checkpoint states, zero validation/test overlap, and exact CSV values. Each candidate CSV contains 1,000 training rows and 11 probes. This aggregate CSV preserves all four candidates (including weight 1 hidden from the figure): **4,044 rows**; the plot displays only **10, 25 and 50**, without B or loss-weight multiplication in its SIGReg panel. Each run covers all 18,042 unique windows from 3,553 official training episodes; 66 real no-op transitions remain in the dataset.

- [Weight 10 curves and checkpoints](../../runs/weight_10/README.md)
- [Weight 25 curves and checkpoints](../../runs/weight_25/README.md)
- [Weight 50 curves and checkpoints](../../runs/weight_50/README.md)
- [Study analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/analysis.json)
- [Independent comparison verification](../../../../../archive/alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_25_50_comparison/verification.json)

The separate weight-10, batch-128 study remains in progress under job 23609618; it is excluded from this equal-exposure weight comparison.

## Linear state probes

- [Current-state and predicted-next-state readouts](probes/README.md)
