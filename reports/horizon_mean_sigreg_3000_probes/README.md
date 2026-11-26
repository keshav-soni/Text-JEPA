# Probes for the 3,000-update horizon-averaged SIGReg-50 model

Completed and independently verified: new checkpoints at 100, 300, 600, 1,000, 2,000 and 3,000, plus shared step zero. Six new current-state readout pairs were fitted. Existing original/expanded initial-state-only SIGReg-50 references and the 1,000-update horizon-averaged readouts were reused; reference curves end at their measured update 1,000.

Final predicted-next scores are **74.07% holding / 44.17% location exact set / 54.38% location macro F1**, versus **70.76% / 42.55% / 50.06%** for the short horizon-averaged run. The long run reached location exact set **45.14% at update 2,000**, then **44.17% at 3,000**. The longer budget also stretches the LR schedule. Same original-training-corpus game-disjoint probe split; no official validation/test episodes or world-model retraining.

[Study](study.json) · [Independent checks](../../results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/probes/independent_verification.json).

Verified all 29,423 serialized rows, independently checked 132 current-state and 528 next-state score records, reproduced all plot data and the image pixel-for-pixel, and visually inspected the figure. Source/checkpoint/input/reused-artifact hashes are verified. Parent training CSV and convergence figure remain unchanged. Both jobs completed with exit 0:0; persistent monitor PID/session/notification receipts are preserved. No commits.
