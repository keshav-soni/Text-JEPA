# ScienceWorld family probes

Held-out **test** linear probes on the frozen ModernBERT mean Text-JEPA (`step_006000`, horizon K=3). Metrics are reported for three ScienceWorld-native families and then macro-averaged with equal family weight.

| Family | Label | Windows | Forecast acc. | Forecast bal. acc. |
|---|---|---:|---:|---:|
| Conduct | connection update or lit bulb | 10036 | 96.7% | 97.4% |
| Thermal | numeric thermometer reading | 12731 | 100.0% | 100.0% |
| Find | carry non-orange / deliver to red box | 2701 | 93.7% | 93.7% |
| **Macro-average** | equal weight per family | — | **96.8%** | **97.0%** |

On windows where the label changes over the horizon, forecast macro-average accuracy is 91.7% (balanced 89.0%).

Observed endpoints remain higher than forecasts (test forecast vs observed gap is small on Conduct/Find; Thermal is saturated). Persistence (`unchanged_start`) is weaker on changed windows, especially Find.

[Test metrics](test_metrics.json) · [Dev metrics](dev_metrics.json) · [Checkpoint](/root/text-jepa-runtime/scienceworld/runs/jepa_pooled6000/checkpoints/step_006000.pt)
