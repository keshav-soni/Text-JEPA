# Text-JEPA: 3,000-update SIGReg training

Completed full-corpus training: batches 64, peak LR 1e-3, SIGReg weights 50.0, seed 42. Exposure: batch 64: 3,000 updates / 192,000 windows. Corpus per supplied run: 42,078 windows / 5,567 trajectories. Candidates shuffle all real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure.

Frozen RoBERTa-base; learned attention pooling; observation projection 768→1024→BatchNorm→GELU→768; action projection 768→1024→LayerNorm→GELU→64; residual next-state MLP 832→1024→1024→768; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, 300-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

SIGReg independently matches the batch at each of the four encoded observation positions (initial plus horizons 1–3), then averages the discrepancies. Future encodings receive SIGReg gradients; prediction targets remain detached. Training latent diagnostics average within-horizon statistics across those four positions; probe spread/effective rank retain the initial-state diagnostic scope.

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure displays SIGReg weights 50. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 64 | 3,000 | 192,000 | 0.2740 | 1.0180 | 44.71 | 283.94% |

- [Job 23912407: logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50)

## Architecture and matched reference

State output 768, actions 64, predictor hidden width 1024; **5,123,136 trainable parameters**, versus 2,073,280 in the reused baseline. [Architecture record](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/architecture.json). [Matched comparison](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/README.md).

The fixed 64-window initial-state effective-rank diagnostic has ceiling 63, even for this 768-dimensional state. These training-only diagnostics cannot establish full latent rank or held-out generalization. State size and predictor width change together, and latent target geometry differs from the baseline. No supervised readouts were fitted. [Checkpoint verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/checkpoint_verification.json); [configuration](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/config.yaml); [final checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/checkpoints/step_003000.pt).

## Final interpretation and independent verification

At 3,000 updates / 192,000 processed windows, the 768-dimensional model has training-pool prediction MSE **0.29356** versus **0.32063** for the reused baseline (8.4% lower), and prediction/identity **0.27395** versus **0.29114** (5.9% lower). Action scrambling increases prediction error by **283.94%** versus **248.38%**, showing action sensitivity on the fixed training diagnostic.

The representation diagnostics do not improve uniformly: initial-state effective rank is **44.71** versus **46.94**, and evaluation-mode SIGReg discrepancy is **0.04317** versus **0.03856**. Mean per-dimension probe standard deviation is **1.0180** versus **1.0233**. Finite losses, spread near one and nontrivial rank show no complete collapse on these measured states, but do not establish full 768-dimensional rank. These are training-only, single-seed measurements in different learned target geometries; they do not establish better semantic state information or held-out performance. No new preferred architecture is selected from these diagnostics alone.

[Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/independent_publication_verification.json) checks every CSV field against the raw logs: 3,031 candidate rows, 6,062 comparison rows and 236,712 numeric field comparisons. Every sampled-window hash and learning rate was checked; source/data and checkpoint hashes match. Both figures reproduced pixel-for-pixel from the saved CSVs and were visually inspected. [Detailed analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/analysis.json). Job 23912407 completed with Slurm exit **0:0**; its terminal notification was delivered to the originating session. No training rerun, supervised readout fitting or commit was performed.
