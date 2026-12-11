# ScienceWorld family probes

Primary probes (equal-weight macro-average):

| Family | Target | Positive when |
| --- | --- | --- |
| Conduct | `conduct_evidence` | circuit connection update or lit bulb |
| Thermal | `thermal_reading` | numeric thermometer reading |
| Find | `find_progress` | carry non-orange / deliver to red box |

Episode text + inventory labels live in `data/scienceworld/{split,split_labels}.jsonl`.
The original run stored fitted probe weights under `/root/text-jepa-runtime/scienceworld/runs/jepa_pooled6000/probes_families_*`. The test metrics are in Git history at `a6fd15f:results/scienceworld/text-jepa/family_probes/test_metrics.json`.
