# BabyAI observation and state evaluation

BERT-WM uses the action-conditioned forecast from the observation/state projector. Zero-shot, three-trajectory ICL and full-weight mixed SFT each answer from their own generated histories. ICL includes training demonstrations in the forecast prompt. All three use the same direct QA prompt. Qwen SFT saw 96,000 next observations and 96,000 state answers.

All methods use the same eligible held-out windows through horizon 7. Figure scores use observation word F1 and exact state answers. The CSV records window counts, number of games or variations, and paired 95% intervals from 2,000 resamples of whole games or variations.

[Vector figure](babyai_generative_wm_comparison.pdf) · [Per-horizon scores](metrics.csv) · [Figure provenance](figure_provenance.json)

## Three-action results

| Task | Windows | BERT-WM | Zero-shot | ICL (3 trajectories) | SFT |
|---|---:|---:|---:|---:|---:|
| Observation reconstruction (F1) | 3150 | 77.8% | 66.7% | 69.4% | 85.6% |
| Tile directly ahead | 3150 | 72.0% | 10.7% | 11.4% | 87.0% |
| Relative heading | 3150 | 46.0% | 32.0% | 33.3% | 67.1% |
| Last-sighting recency | 3150 | 31.2% | 34.5% | 33.5% | 78.8% |
| Remembered landmark position | 3150 | 32.1% | 27.9% | 27.7% | 57.3% |

The four state questions cover the tile ahead, heading relative to episode start, and the recency and position of a non-mission landmark within the last 16 observations. Greedy decoding uses a 256-token cap for observations and 192 for state answers.

[Training and evaluation script](../../../../scripts/run_babyai_observation_state.sh) · [Question definitions](../../../../data/decoder_tasks/babyai/README.md)
