# ScienceWorld / Text-JEPA results

| Study | What it measures |
| --- | --- |
| [Family probes](family_probes/README.md) | Conduct / Thermal / Find linear probes on forecast states (test). |
| [Family decoder](family_decoder/README.md) | Same three families via a mixed Qwen projection (test current + K=3 rollouts). |

Primary numbers use the official **test** split. Macro-average = equal weight over the three families.

Weights are **not** in this downloadable tree. On the training machine they live at:

`/root/text-jepa-runtime/scienceworld/runs/`

| Run | Path |
| --- | --- |
| JEPA 6000 | `.../jepa_pooled6000/` |
| Decoder bundle | `.../decoder_families/` (+ `decoder_families_testrollout/`) |
| Mixed decoder 1k | `.../mixed_decoder_families/` |

[Summary JSON](summary.json) · [ALFWorld Text-JEPA results](../../alfworld/text-jepa/README.md) · [Results index](../../README.md)
