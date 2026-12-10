# ScienceWorld family decoder

Frozen ModernBERT mean → 1,000-update mixed Qwen3-4B projection, trained with reconstruction, inverse actions, and three family yes/no QA tasks (`conduct_evidence`, `thermal_reading`, `find_progress`).

## Test current states

| Task | Examples | Exact match |
|---|---:|---:|
| Conduct evidence | 11161 | 89.9% |
| Thermal reading | 13787 | 100.0% |
| Find progress | 3601 | 98.3% |
| **Macro-average** | — | **96.1%** |

## Test open-loop rollouts (K=3)

Same family prompts on held-out test windows. Forecast uses the JEPA predictor; unchanged_start copies the start state; observed_endpoint encodes the true endpoint.

| Method | Conduct | Thermal | Find | Macro |
|---|---:|---:|---:|---:|
| Observed endpoint | 88.8% | 100.0% | 97.8% | **95.5%** |
| Forecast | 88.2% | 100.0% | 95.3% | **94.5%** |
| Unchanged start | 71.3% | 92.6% | 67.3% | **77.1%** |

Forecast beats persistence by 17.5 percentage points on the family macro-average.

[Current scores](test_current_scores.json) · [Forecast scores](test_rollout_forecast_scores.json) · [Training run](training_run.json) · [Projection](/root/text-jepa-runtime/scienceworld/runs/mixed_decoder_families/projection.pt)
