# BabyAI frozen-mean LLM decoder

One projection maps the 768-dimensional frozen ModernBERT mean to a single soft input token for frozen Qwen3-4B. The 3,000-update fit used 3,000 training episodes, seed 42, and 64 examples per update. All 27,787 training frames contributed to reconstruction. State QA used non-mission landmarks for recency and position.

## Held-out results

Greedy decoding on 500 test episodes. Scores are exact match, except for reconstruction, which uses word F1. The constant baseline always outputs the most frequent training answer for that task. The three-step columns share the same eligible windows.

| Task | Constant on current | Encoded current | Unchanged start, 3 steps | WM forecast, 3 steps | Encoded endpoint, 3 steps |
|---|---:|---:|---:|---:|---:|
| Front tile | 73.4% | 79.3% | 62.1% | 71.8% | 74.7% |
| Last-sighting recency | 39.2% | 37.4% | 30.3% | 31.0% | 32.4% |
| Remembered landmark position | 39.2% | 35.2% | 31.5% | 31.9% | 30.6% |
| Heading from episode start | 28.9% | 64.6% | 24.5% | 48.9% | 49.6% |
| Inverse action | 54.1% | 97.0% | 38.0% | 98.5% | 96.5% |
| Observation reconstruction | — | 84.2% | 66.2% | 76.1% | 82.8% |

Current-state reconstruction matched the complete observation on 1.5% of frames. In the inverse task, the encoded endpoint history includes the preceding command. The forecast endpoint is produced by applying that command through the dynamics model.

![BabyAI decoder scores from zero through ten environment actions](heldout_rollouts_3k/scores_by_horizon.png)

## Memory for landmarks outside the current view

The two memory questions name the same object at a frame. An exact position requires both signed coordinates in the current egocentric frame. The subset below includes endpoints with a sighting 1–15 observations ago. At three steps it additionally requires that the sighting occurred by the forecast start.

| Task | Current examples | Encoded current | Three-step examples | Unchanged start | WM forecast | Encoded endpoint |
|---|---:|---:|---:|---:|---:|---:|
| Last-sighting recency | 1,346 | 4.7% | 584 | 1.4% | 3.3% | 2.7% |
| Remembered landmark position | 1,346 | 0.6% | 584 | 0.0% | 0.0% | 0.0% |

Of the 1,346 held-out current frames in this memory subset, the encoder history retained the last sighting in 1,223 and omitted it in 123 under the existing 512-token context limit.

Both current-state memory scores fall below the 39.2% accuracy obtained by always answering `not seen`. At three steps, the projection recovered the exact hidden position on zero of the 584 windows with the last sighting available by the forecast start.

## Artifacts

[All scores, sample sizes and paired episode-bootstrap intervals](heldout_rollouts_3k/metrics.csv) · [Raw generations](heldout_rollouts_3k/predictions.jsonl.gz) · [Current-state QA slices](test_scores_3k.json) · [Training losses and coverage](training_summary.json) · [Evaluation provenance](heldout_rollouts_3k/provenance.json) · [Projection checkpoint](../../../../runs/babyai_mixed_decoder_3k/projection.pt) · [Task definitions and reproduction](../../../../data/decoder_tasks/babyai/README.md)

[Generative SFT, zero-shot and three-shot on the same test windows](../../generative_wm/README.md)
