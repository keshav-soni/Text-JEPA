# Text-JEPA learning-rate / batch-size / SIGReg sweep

**8 completed training-only candidates** (unscaled SIGReg), seed 42, job 23608251. Each candidate saw the same 1,024 windows drawn from 256 official training trajectories; 64 of these windows form the diagnostic probe. No validation/test episodes or held-out split were used. There are **192 optimizer updates** in the original logs.

![All candidate loss curves](convergence.png)

[All steps and probe scores](metrics.csv). Click a learning rate below to open that candidate's six-panel curves and metrics.

| Learning rate / candidate | Batch | SIGReg weight | Prediction / identity ↓ | Latent std | Effective rank | Scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [3e-4](../lr_batch_sigreg_weights_1_10_lr_3e-4_batch_32_sigreg_10/README.md) | 32 | 10 | 0.509 | 1.036 | 19.74 | 1.12% |
| [1e-3](../lr_batch_sigreg_weights_1_10_lr_1e-3_batch_64_sigreg_10/README.md) | 64 | 10 | 0.513 | 0.759 | 18.79 | 3.04% |
| [1e-3](../lr_batch_sigreg_weights_1_10_lr_1e-3_batch_32_sigreg_1/README.md) | 32 | 1 | 0.571 | 1.042 | 18.05 | 2.48% |
| [3e-4](../lr_batch_sigreg_weights_1_10_lr_3e-4_batch_64_sigreg_10/README.md) | 64 | 10 | 0.611 | 0.700 | 16.65 | 0.52% |
| [1e-3](../lr_batch_sigreg_weights_1_10_lr_1e-3_batch_32_sigreg_10/README.md) | 32 | 10 | 0.621 | 1.006 | 20.80 | 10.85% |
| [3e-4](../lr_batch_sigreg_weights_1_10_lr_3e-4_batch_32_sigreg_1/README.md) | 32 | 1 | 0.652 | 1.008 | 17.76 | 0.58% |
| [1e-3](../lr_batch_sigreg_weights_1_10_lr_1e-3_batch_64_sigreg_1/README.md) | 64 | 1 | 0.657 | 0.873 | 15.38 | 0.37% |
| [3e-4](../lr_batch_sigreg_weights_1_10_lr_3e-4_batch_64_sigreg_1/README.md) | 64 | 1 | 0.813 | 0.585 | 17.07 | 0.31% |

Within this published subset, the strongest prediction/identity ratio is lr0.0003_b32_sig10. This is a short training-only comparison, not a converged or held-out selection. Inspect action scrambling and latent spread/effective rank alongside prediction error before choosing settings. Batch 16 is retired and excluded from this catalog. Raw minimum MSE alone can favor smaller latent spread and is insufficient for selection. At equal window exposure, larger batches receive fewer optimizer updates.


Curves contain unsmoothed training-batch measurements. Prediction loss sums three horizon MSEs, each averaged over batch and features. Raw SIGReg is the characteristic-function discrepancy with no multiplication by batch size. The weighted contribution is computed as `sigreg_weight * raw_sigreg_loss`. The SIGReg figure panel always plots `sigreg_discrepancy`, without the loss weight or any batch multiplier. Historical training rows divide the logged statistic by the candidate batch size; historical probe rows divide by their fixed probe batch size of 32. In current unscaled runs, discrepancy and raw logged SIGReg are identical. Historical total objectives and weighted contributions are preserved exactly as logged, not retrospectively changed. Total objectives with different weights are different objectives. The encoder and detached targets change during training, so raw MSE alone cannot rank candidates reliably.

The CSV includes initial and final 64-window training-pool probes, recorded in evaluation mode, separately from training-batch rows. There is no held-out split. Probe values are not extra training-curve points. Step indices in the source log are zero-based; published optimizer steps are one-based. `scheduler_next_learning_rate` preserves the source's post-scheduler value, not the LR applied to that same update. Blank cells identify measurements that were not recorded; per-step memory and per-step effective rank were not collected. Trial memory peaks include the final diagnostic evaluation.

Every candidate saw the same 1,024 training windows (batch 32: 32 updates, batch 64: 16 updates); BatchNorm running-statistic warm-up also differs. One seed and one short pass establish early fitting behavior, not converged settings or generalization. The frozen RoBERTa backbone, observation BatchNorm/GELU MLP, action LayerNorm/GELU MLP, and three-step residual predictor match the frozen source. AdamW uses weight decay 0.01, warmup/cosine scheduling, and gradient clipping at 1.0. Input budgets are 510 text tokens / 512 including special tokens, and 32 action tokens. These pilots did not save per-trial model checkpoints.

Original run: [/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z). [Source logs](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z/steps.jsonl) · [Final analysis](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z/analysis.json) · [Verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z/verification.json). Large artifacts and frozen source remain at their original work paths.
