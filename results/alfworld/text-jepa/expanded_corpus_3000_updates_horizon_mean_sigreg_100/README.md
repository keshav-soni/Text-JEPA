# Text-JEPA: 3,000-update SIGReg training

Completed full-corpus training: batches 64, peak LR 1e-3, SIGReg weights 100.0, seed 42. Exposure: batch 64: 3,000 updates / 192,000 windows. Corpus per supplied run: 42,078 windows / 5,567 trajectories. Candidates shuffle all real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 128→512→512→64; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 300-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

SIGReg independently matches the batch at each of the four encoded observation positions (initial plus horizons 1–3), then averages the discrepancies. Future encodings receive SIGReg gradients; prediction targets remain detached. Training latent diagnostics average within-horizon statistics across those four positions; probe spread/effective rank retain the initial-state diagnostic scope.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure displays SIGReg weights 100. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 64 | 3,000 | 192,000 | 0.3002 | 1.0138 | 48.32 | 243.06% |

- [Job 23847546: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100)

## Interpretation and verification

This is completed 3,000-update training, with 192,000 processed windows (4.563 corpus passes). The fixed 64-window training diagnostic ends at prediction/identity 0.30017, latent std 1.0138, effective rank 48.32 and action-scrambling error increase 243.06%. The completed weight-50 reference has ratio 0.29114 and effective rank 46.94; this run increases effective rank by 1.38. Finite losses, spread near one and increasing measured rank show no complete representation collapse on these training windows. Effective rank is the exponential entropy of singular values of centered initial-state embeddings; it is not the rank of every encoded horizon or a full-corpus measurement. These single-seed training diagnostics do not establish improved semantic readouts or held-out generalization. Supervised state probes are now available separately below.

[Compare weights 50, 75 and 100](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison/README.md). [Final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100/checkpoints/step_003000.pt), [frozen configuration](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100/config.yaml), [expanded training corpus](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2_agenttraj_l_placement_translation_expansion/alfworld_train.jsonl), [step logs](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100/steps.jsonl), [diagnostic logs](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100/probes.jsonl). [Independent CSV/plot verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_100/independent_publication_verification.json); [checkpoint/source/data verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_100/checkpoint_verification.json). All 3,000 step samplers and learning rates were checked; all 3,031 CSV rows agree with the logs, and the saved figure reproduces exactly from those values.


## Matched state probes

[Current-state and one-step next-state probes](probes/README.md) · [Probe figure](probes/convergence.png) · [Probe metrics](probes/metrics.csv). Training measurements above retain their original scope.
