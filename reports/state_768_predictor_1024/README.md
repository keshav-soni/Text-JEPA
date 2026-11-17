# 768-dimensional state experiment: completed

Job **23912407** completed all **3,000 updates / 192,000 windows**, exit **0:0**. State768, action64, predictor hidden1024; **5,123,136 trainable parameters**. Batch64, peak LR1e-3, SIGReg50 averaged over encoded horizons0–3, seed42, 300-update linear warmup then cosine. Expanded official training corpus: 5,567 trajectories / 42,078 windows; no held-out split or batch multiplier. The completed 64-dimensional baseline is reused.

Prediction/identity improved from **0.29114 to 0.27395** (5.9% lower). Effective rank decreased from **46.94 to 44.71**; evaluation-mode SIGReg discrepancy increased from **0.03856 to 0.04317**. This is a modest training-diagnostic improvement, not evidence of better semantic readouts or held-out generalization. The fixed 64-state rank probe has centered ceiling63 and cannot measure the full rank of a768-dimensional state.

- [Candidate report](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/README.md)
- [Matched architecture comparison](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/README.md)
- [Comparison figure](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/convergence.png)
- [All comparison metrics](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/metrics.csv)
- [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/independent_publication_verification.json)
- [Work run, config, raw logs and checkpoints](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50)
- [Study and monitor records](study.json)

55 targeted offline tests passed. Interactive preflight checkpoint resumed for production; checkpoint/data/source hashes, sampling and schedule verified. All CSV fields match logs (3,031 candidate rows / 6,062 comparison rows); both plots reproduced pixel-for-pixel and were visually inspected. Persistent monitor PID/session1811720/1811720 recorded ready and terminal notification delivery to the originating conversation; monitoring finished after verified publication. No new supervised readouts or commits.
