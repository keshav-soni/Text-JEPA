# ScienceWorld observation and state evaluation

BERT-WM uses the action-conditioned forecast from the observation/state projector. Zero-shot, three-trajectory ICL and full-weight mixed SFT each answer from their own generated histories. ICL includes training demonstrations in the forecast prompt. All three use the same direct QA prompt. Qwen SFT saw 96,000 next observations and 96,000 state answers.

All methods use the same eligible held-out windows through horizon 7. Figure scores use observation word F1 and exact state answers. The CSV records window counts, number of games or variations, and paired 95% intervals from 2,000 resamples of whole games or variations.

[Vector figure](scienceworld_generative_wm_comparison.pdf) · [Per-horizon scores](metrics.csv) · [Figure provenance](figure_provenance.json)

## Three-action results

| Task | Windows | BERT-WM | Zero-shot | ICL (3 trajectories) | SFT |
|---|---:|---:|---:|---:|---:|
| Observation reconstruction (F1) | 4358 | 70.9% | 81.9% | 93.9% | 96.0% |
| Agent room | 4358 | 87.5% | 94.8% | 94.8% | 99.5% |
| Carried items | 4358 | 92.2% | 27.2% | 26.0% | 83.5% |
| Temperature (°C) | 1231 | 26.9% | 27.0% | 31.7% | 40.9% |
