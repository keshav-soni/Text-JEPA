# Original vs expanded corpus: SIGReg-50 loss curves

Completed **1,000 updates at batch 64, peak LR 1e-3, SIGReg weight 50, seed 42**, with **64,000 processed training windows per run**. The expanded dataset contains 5,567 successful trajectories and 42,078 K=3 windows, versus 3,553 trajectories and 18,042 windows in the original Agent-G2 corpus. Same 3,553 official training games; no validation/test games or held-out split. Start a fresh model initialization under seed 42, rather than continuing the old trained checkpoint. The new run's interactive preflight checkpoint is resumed for production without repeating its updates.

![Convergence curves](convergence.png)

[All recorded metrics](metrics.csv). The curves are unsmoothed. Axes retain optimizer updates and processed windows. Both runs process 64,000 windows, representing 3.547 original-corpus data passes versus 1.521 expanded-corpus passes; these are exposure ratios, not literal complete epochs, since the sampler drops incomplete batches. Each epoch shuffles with `Random(42 + epoch)`. The expanded corpus mixes original Agent-G2 trajectories, unchanged AgentTraj-L trajectories and explicitly labeled placement-command translations; see the [dataset recipe](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/agentg2_agenttraj_l_placement_translation_expansion/README.md).

Frozen RoBERTa-base (pinned `e2da8e2f811d1448a5b465c236feacd80ffbac7b`); separate learned pooling heads; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual 128→512→512→64 predictor. Detached targets; no EMA. AdamW, weight decay .01, gradient clip 1, FP32, 100-update linear warmup followed by cosine decay, three-step prediction summed with discount 1, 510-token history budget, observation/action limits 512/32. SIGReg: 1,024 directions, 17 knots, no batch multiplier. Its figure panel shows the unweighted discrepancy; CSV retains total, prediction, raw/weighted SIGReg, per-horizon losses, health, timing and memory measurements.

| Corpus | Trajectories | Dataset windows | Exposure passes | Last-100 mean prediction ↓ | Last-100 mean SIGReg discrepancy ↓ | Final probe prediction / identity ↓ | Final probe effective rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Agent-G2 (18,042 windows) | 3,553 | 18,042 | 3.547 | 0.168816 | 0.011725 | 0.2948 | 41.76 |
| Expanded corpus (42,078 windows) | 5,567 | 42,078 | 1.521 | 0.184032 | 0.012175 | 0.2572 | 40.18 |

Training losses use different trajectory distributions. Learned target geometry can differ between runs, so lower prediction MSE or total loss alone does not establish better representations. Probes retain the original recipe: a fixed random 64-window sample from each run's own training pool, evaluated at initialization and every 100 updates. Those probe sets differ across corpora; their ratios and ranks are descriptive training diagnostics, not a common held-out comparison or a task-success evaluation. Longer AgentTraj-L histories may also be truncated more often under the unchanged text budget. This experiment does not isolate dataset size from the changed trajectory mixture.

Verification checks every source/config/data hash, all 1,000 optimizer steps and deterministic batch-index hashes per run, the applied LR schedule, finite metrics, loss decomposition, source-code equality for model/loss/training/data logic, serialized CSV agreement with logs and PNG decoding. Final checkpoint verification and persistent monitor receipts remain in the original work run. No old experiment was replaced, and no commits or pushes were made.

- [Original Agent-G2 (18,042 windows): logs, config, probes and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50)
- [Expanded corpus (42,078 windows): logs, config, probes and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_sigreg_50)

[Verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/original_vs_expanded_corpus_1000_updates_sigreg_50/verification.json) · [Publication identity](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/original_vs_expanded_corpus_1000_updates_sigreg_50/publication.json).

## Interpretation

Both runs follow similar convergence: total loss and SIGReg discrepancy fall quickly, while prediction loss declines more slowly after the initial increase in latent scale. During updates 901–1,000, original versus expanded means are **0.7551 / 0.7928 total loss**, **0.1688 / 0.1840 prediction loss**, and **0.011725 / 0.012175 unweighted SIGReg discrepancy**. The expanded run is respectively **5.0%, 9.0% and 3.8% higher** on these training-distribution measurements. This fixed-budget, single-seed experiment therefore does not show a training-loss reduction from expanding the corpus. The changed trajectory mixture and fewer corpus passes may contribute; this comparison does not isolate their effects.

There is no evidence of variance collapse: final probe latent std is **1.014 / 0.973**, minimum std **0.764 / 0.755**, and effective rank **41.76 / 40.18**. The expanded run's final own-pool probe prediction/identity is **0.2572** versus **0.2948** for the original, but probe sets and learned target geometry differ, so this does not establish superior representations or generalization. Action-scrambling penalties are **213.0% / 282.0%** on those respective pools.

Both runs process 64,000 windows. Verified unique sampled window indices are **18,042/18,042 original** and **42,068/42,078 expanded**; ten expanded windows are never sampled because incomplete batches are dropped. The expanded run's median compute plus collation is **1.981 s/update** on A40, versus **1.915 s/update** originally. Expanded peak allocated/reserved memory is **1.717 / 3.049 GiB**. No OOMs or nonfinite training measurements occurred.

[Independent metric/checkpoint/publication checks](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/original_vs_expanded_corpus_1000_updates_sigreg_50/independent_publication_verification.json) · [Detailed analysis](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/original_vs_expanded_corpus_1000_updates_sigreg_50/analysis.json) · [Checkpoint verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/original_vs_expanded_corpus_1000_updates_sigreg_50/checkpoint_verification.json).
