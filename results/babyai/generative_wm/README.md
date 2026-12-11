# BabyAI generative world models

All three Qwen3-4B generators forecast the next observation from the public goal, interaction history, and recorded action. Zero-shot uses the base model. Three-shot adds three complete, fixed training episodes sampled with seed 42. SFT trains all model parameters using next-observation tokens and EOS as targets.

## Three-step test results

Each row uses the same 3,150 windows from the original 500 held-out episodes. Observations use whitespace word F1. All five question-answer tasks use exact match. The last column compares SFT with the latent forecast using 2,000 paired resamples of whole episodes.

| Task | Unchanged start | Latent WM | Zero-shot | Three-shot | SFT | SFT minus latent, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Observation, word F1 | 66.2% | 76.1% | 66.7% | 69.4% | 87.5% | +11.4 [+10.8, +11.9] |
| Front tile | 62.1% | 71.8% | 57.8% | 60.0% | 73.0% | +1.2 [+0.1, +2.2] |
| Last-sighting recency | 30.3% | 31.0% | 30.4% | 31.0% | 31.8% | +0.8 [-0.6, +2.1] |
| Remembered landmark position | 31.5% | 31.9% | 31.2% | 29.6% | 30.7% | -1.2 [-2.0, -0.5] |
| Heading from episode start | 24.5% | 48.9% | 35.9% | 37.4% | 49.2% | +0.3 [-1.4, +2.0] |
| Inverse action | 38.0% | 98.5% | 83.0% | 90.2% | 96.4% | -2.1 [-2.8, -1.5] |

![Test scores across ten forecast horizons](scores_by_horizon.png)

## Landmark memory

The following three-step windows query an out-of-view landmark last seen by the forecast start.

| Task | Windows | Latent WM | Zero-shot | Three-shot | SFT |
|---|---:|---:|---:|---:|
| Last-sighting recency | 584 | 3.3% | 1.7% | 1.2% | 2.1% |
| Remembered landmark position | 584 | 0.0% | 0.0% | 0.2% | 0.0% |

## Protocol

At each start the model sees the genuine history. Each subsequent action is followed by the model's own generated observation. Greedy decoding uses the projection evaluation's 256-token observation cap. Observation scores use the generated text directly. For QA the frozen BabyAI ModernBERT mean encoder embeds the generated history using its 512-token context. The existing frozen projection and base Qwen then answer the original endpoint question with a 16-token cap. Inverse action receives two successive states. The executed action is supplied during forecasting.

The evaluation contains 21,846 positive-horizon forecast windows. At horizon zero the observation is supplied verbatim, and QA reuses the encoded-current prediction.

SFT used five complete passes over 3,000 episodes and 24,787 transitions per pass. Batch size was 128 episodes with microbatches of two. The epoch-five checkpoint was fixed before test evaluation. The 6-episode development diagnostic had token cross-entropy 1.038 at initialization and 0.064 at epoch five.

[Metrics, counts, slices and paired intervals](metrics.csv) · [Joined predictions](predictions.jsonl.gz) · [Training metrics](training.json) · [Provenance](provenance.json) · [Reproduction script](../../../scripts/run_generative_babyai.sh) · [Projection-decoder reference](../text-jepa/decoder_tasks/README.md)
