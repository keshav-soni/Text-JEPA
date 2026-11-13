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

Different SIGReg weights define different total objectives; a lower total is not a common model-quality score. Assess prediction/identity together with latent spread, effective rank, and action sensitivity. This training-only, single-seed comparison does not select a new weight for semantic state readout quality: supervised probes for weights 75 and 100 are now reported separately below. Preserve all candidates; no winning weight is declared from total loss alone.

## Observed outcome

At the same 192,000-window exposure, increasing the weight raises the measured initial-state effective rank modestly: 46.94 (weight 50), 47.80 (75) and 48.32 (100). Latent std stays near one for all three. Final training-pool prediction/identity is 0.29114, 0.29097 and 0.30017 respectively. Thus weight 75 is essentially equal to 50 on this diagnostic, while weight 100 has a slightly higher ratio despite its higher rank. These diagnostics provide no clear reason to select a higher weight for prediction quality. No replacement best weight is selected; the completed weight-50 reference and every new candidate are preserved.

Rank uses the same 64 initial-state embeddings in evaluation mode, with exponential entropy of centered singular values. It measures neither the whole training pool nor each future horizon. Training std and discrepancy instead average encoded horizons 0–3. Finite checkpoints, latent spread near one and increasing rank show no complete representation collapse on the measured states. This is a single-seed, training-only comparison with no held-out split or control-success measurement. Supervised probes are reported separately below.

Each individual result folder includes its own CSV, eight-panel figure, final checkpoint link and source logs:

- [SIGReg 50](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/README.md); [final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50/checkpoints/step_003000.pt).
- [SIGReg 75](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_75/README.md); [final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_75/checkpoints/step_003000.pt).
- [SIGReg 100](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_100/README.md); [final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100/checkpoints/step_003000.pt).

[Independent verification of all 9,093 comparison rows and plotted series](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison/independent_publication_verification.json).


## Matched state probes

[Current-state and one-step next-state probes](probes/README.md) · [Probe figure](probes/convergence.png) · [Probe metrics](probes/metrics.csv). Training measurements above retain their original scope.
