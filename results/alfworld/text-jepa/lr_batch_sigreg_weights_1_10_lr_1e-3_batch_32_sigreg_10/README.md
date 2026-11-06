# Text-JEPA pilot: LR 1e-3, batch 32, SIGReg 10

Completed training-only pilot (**unscaled SIGReg**), seed 42: **32 optimizer updates / 1,024 training windows**. Job 23608251 on NVIDIA A40; float32.

| Final training-pool probe metric | Value |
| --- | ---: |
| Prediction loss (three-horizon sum) | 0.775259 |
| Identity prediction loss | 1.248132 |
| Prediction / identity | 0.621135 |
| Error reduction versus identity | 37.89% |
| Error increase with scrambled actions | 10.85% |
| Raw SIGReg (probe batches of 32) | 0.084768 |
| Mean latent standard deviation | 1.006064 |
| Effective rank | 20.795 |

![Training convergence](convergence.png)

[All step/probe metrics](metrics.csv) · [Sweep comparison](../lr_batch_sigreg_weights_1_10/README.md)

Curves contain unsmoothed training-batch measurements. Prediction loss sums three horizon MSEs, each averaged over batch and features. Raw SIGReg is the characteristic-function discrepancy with no multiplication by batch size. The weighted contribution is computed as `sigreg_weight * raw_sigreg_loss`. The SIGReg figure panel always plots `sigreg_discrepancy`, without the loss weight or any batch multiplier. Historical training rows divide the logged statistic by the candidate batch size; historical probe rows divide by their fixed probe batch size of 32. In current unscaled runs, discrepancy and raw logged SIGReg are identical. Historical total objectives and weighted contributions are preserved exactly as logged, not retrospectively changed. Total objectives with different weights are different objectives. The encoder and detached targets change during training, so raw MSE alone cannot rank candidates reliably.

The CSV includes initial and final 64-window training-pool probes, recorded in evaluation mode, separately from training-batch rows. There is no held-out split. Probe values are not extra training-curve points. Step indices in the source log are zero-based; published optimizer steps are one-based. `scheduler_next_learning_rate` preserves the source's post-scheduler value, not the LR applied to that same update. Blank cells identify measurements that were not recorded; per-step memory and per-step effective rank were not collected. Trial memory peaks include the final diagnostic evaluation.

Every candidate saw the same 1,024 training windows (batch 32: 32 updates, batch 64: 16 updates); BatchNorm running-statistic warm-up also differs. One seed and one short pass establish early fitting behavior, not converged settings or generalization. The frozen RoBERTa backbone, observation BatchNorm/GELU MLP, action LayerNorm/GELU MLP, and three-step residual predictor match the frozen source. AdamW uses weight decay 0.01, warmup/cosine scheduling, and gradient clipping at 1.0. Input budgets are 510 text tokens / 512 including special tokens, and 32 action tokens. These pilots did not save per-trial model checkpoints.

Original run and frozen source: [/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z). [Source step logs](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z/steps.jsonl) · [Final trial records](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z/trials.jsonl) · [Verification](/work/hdd/bgzj/skumar4/text-jepa/training-runs/interactive_sigreg_weights_1_10_20261106T171109Z/verification.json).
