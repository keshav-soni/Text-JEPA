# ALFWorld / Text-JEPA results

Reports are organized by the main experimental question. Start with each study’s comparison; individual run exports live under `runs/`. Linear state probes live under the corresponding run or comparison in `probes/`.

| Study | Main question |
| --- | --- |
| [Dataset preparation](dataset_preparation/README.md) | How were public trajectories audited, replayed, and expanded? |
| [Learning rate, batch size, and SIGReg sweep](learning_rate_batch_size_sigreg_sweep/README.md) | How do the eight initial learning-rate, batch-size, and SIGReg settings compare? |
| [SIGReg weight on the original corpus](sigreg_sweep_original_corpus/README.md) | How does SIGReg weight affect training on the original corpus at 1,000 updates? |
| [Batch size comparison](batch_size_comparison/README.md) | How do batches 64 and 128 compare at SIGReg 10 and 1,000 optimizer updates? |
| [Original versus expanded corpus](original_vs_expanded_corpus/README.md) | How does the original versus expanded trajectory mixture affect training with SIGReg 50? |
| [Horizon-mean SIGReg weight on the expanded corpus](sigreg_sweep_expanded_corpus_horizon_mean/README.md) | How do SIGReg weights 50, 75, and 100 compare after 3,000 updates when regularization averages encoded horizons 0–3? |
| [State dimension and predictor capacity](state_dimension_predictor_capacity/README.md) | How do the 64-dimensional state / 512-wide predictor and 768-dimensional state / 1,024-wide predictor compare? |
| [Observation reconstruction](observation_reconstruction/README.md) | What can frozen Qwen3-4B reconstruct from a single token derived from frozen RoBERTa or a trained world model? |

## Layout and provenance

All 39 original report exports are retained. All 88 CSV/image artifacts retain their original bytes. Existing report prose and example text are unchanged apart from link destinations. Shared baselines are stored once and linked from other studies.

[The layout map](../../../scripts/results_paths.py) maps stable experiment IDs to report directories. Publishers use `scripts/results_paths.py` to resolve these IDs; archive paths and experiment IDs remain unchanged. For a new experiment, add its stable ID and study-relative destination to `LAYOUT` before publishing. Unmapped historical exporters retain their existing path behavior.

[Historical archive](../../archive/alfworld/text-jepa/) contains original publication records and superseded exports. Its recorded paths/hashes describe the historical publication layout.

[Results index](../../README.md)
