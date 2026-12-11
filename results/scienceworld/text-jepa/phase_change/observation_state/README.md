# ScienceWorld observation and state evaluation

One projector trained on observed-state vectors for 3,000 updates with 96,000 current-observation reconstructions and 96,000 state answers. Encoded endpoint, action-conditioned rollout and persistent starting state use the same projector.

All methods use the same eligible held-out windows through horizon 7. Figure scores use observation word F1 and exact state answers. The CSV records window counts, number of games or variations, and paired 95% intervals from 2,000 resamples of whole games or variations.

[Vector figure](scienceworld_decoder_evaluation.pdf) · [Per-horizon scores](metrics.csv) · [Figure provenance](figure_provenance.json)

## Three-action results

| Task | Windows | Action-conditioned rollout | Encoded endpoint | Persistent state |
|---|---:|---:|---:|---:|
| Observation reconstruction (F1) | 4358 | 70.9% | 69.0% | 12.9% |
| Agent room | 4358 | 87.5% | 87.3% | 76.7% |
| Carried items | 4358 | 92.2% | 91.1% | 78.8% |
| Temperature (°C) | 1231 | 26.9% | 31.0% | 7.1% |
