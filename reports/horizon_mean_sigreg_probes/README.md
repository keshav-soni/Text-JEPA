# SIGReg-50 matched state probes

Completed and independently verified. Current-state and one-step next-state readouts at updates 0, 100, 300, 600 and 1,000 compare only SIGReg weight 50: original-corpus initial-state regularization, expanded-corpus initial-state regularization, and expanded-corpus horizon-averaged regularization. Eight new current-state readouts were fitted (two targets at four checkpoints); existing initialization and baseline readouts were reused. No world models were trained.

At update 1,000, horizon averaging gives predicted-next holding **70.76%** versus **73.43%** for the matching expanded baseline; location exact-set accuracy is **42.55%** versus **42.62%**. Original-corpus SIGReg-50 scores **69.53% / 45.20%** on those two metrics. These are held-out readouts on training-corpus games, using the unchanged split, not unseen-environment evaluation.

[Study](study.json) · [Verification](../../results/archive/alfworld/text-jepa/expanded_corpus_1000_updates_horizon_mean_sigreg_50/probes/independent_verification.json)

Verified all 20,205 exported rows against generated records, independently checked 450 score records and their plot values, and reproduced the published image pixel-for-pixel. All frozen sources/checkpoints and reused artifacts were hash-checked. Parent training CSV and convergence figure are unchanged; its README links to the new probe component. Both Slurm jobs completed with exit 0:0 and recorded terminal notification delivery. No commits were made.
