# BabyAI observation and state evaluation

One projector trained on observed-state vectors for 3,000 updates with 96,000 current-observation reconstructions and 96,000 state answers. Encoded endpoint, action-conditioned rollout and persistent starting state use the same projector.

All methods use the same eligible held-out windows through horizon 7. Figure scores use observation word F1 and exact state answers. The CSV records window counts, number of games or variations, and paired 95% intervals from 2,000 resamples of whole games or variations.

[Vector figure](babyai_decoder_evaluation.pdf) · [Per-horizon scores](metrics.csv) · [Figure provenance](figure_provenance.json)

## Three-action results

| Task | Windows | Action-conditioned rollout | Encoded endpoint | Persistent state |
|---|---:|---:|---:|---:|
| Observation reconstruction (F1) | 3150 | 77.8% | 86.2% | 66.9% |
| Tile directly ahead | 3150 | 72.0% | 76.0% | 61.2% |
| Relative heading | 3150 | 46.0% | 46.9% | 24.6% |
| Last-sighting recency | 3150 | 31.2% | 32.4% | 29.7% |
| Remembered landmark position | 3150 | 32.1% | 31.5% | 31.7% |

The four state questions cover the tile ahead, heading relative to episode start, and the recency and position of a non-mission landmark within the last 16 observations. Greedy decoding uses a 256-token cap for observations and 192 for state answers.

[Training and evaluation script](../../../../../scripts/run_babyai_observation_state.sh) · [Question definitions](../../../../../data/decoder_tasks/babyai/README.md)
