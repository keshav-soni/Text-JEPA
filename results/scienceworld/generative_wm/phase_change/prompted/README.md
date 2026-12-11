# Zero- and three-shot ScienceWorld forecasts

The unmodified Qwen3-4B predicts the next observation from the public interaction history and the supplied action. Three-shot includes three complete training episodes selected once with seed 42. Both variants feed their own observations back after the forecast start. The comparisons use the original 94 held-out phase-change variations and all 41,230 forecast windows across horizons one through ten.

## Three-step test results

Observation word F1 compares the generated text directly with the recorded observation. The other tasks use exact match from the same frozen ModernBERT encoder, projection and Qwen QA decoder as the SFT evaluation.

| Task | Windows | Zero-shot | Three-shot | Generative SFT | Latent WM |
|---|---:|---:|---:|---:|---:|
| Observation word F1 | 4,358 | 81.9% | 93.9% | 98.3% | 68.1% |
| Agent room | 4,358 | 86.5% | 88.1% | 87.9% | 88.7% |
| Carried items besides orange | 4,358 | 86.4% | 93.1% | 93.7% | 95.2% |
| Temperature in °C | 1,231 | 21.7% | 27.8% | 30.5% | 27.2% |
| Full preceding command | 4,358 | 14.9% | 23.0% | 24.4% | 23.8% |

Three demonstrations changed three-step observation word F1 by +12.0 percentage points versus zero-shot (paired 95% interval +10.6 to +13.8). Full observations matched exactly on 53.6% of zero-shot, 67.5% of three-shot, and 90.9% of SFT windows. At ten steps their word F1 scores were 76.5%, 89.4%, and 97.6%, respectively.

![Matched ScienceWorld scores through ten actions](test_rollouts.png)

## Evaluation details

Greedy forecasting used vllm 0.10.2, BF16 weights, disabled thinking, and the original cap of 387 output tokens. The shared readout uses the original 32-token QA cap and receives pairs of successive embeddings for inverse action. Horizon zero copies the observed text and reuses the measured encoded-current QA answers. The figure starts at horizon one.

The three training demonstrations were `measure-melting-point-unknown-substance/35`, `measure-melting-point-known-substance/117`, `boil/8`. The reported uncertainty in the three-step paired comparisons resamples whole test variations with replacement 2,000 times.

[All scores and diagnostic slices](metrics.csv) · [Paired three-step comparisons](prompted_pairs_h3.json) · [Joined predictions](predictions.jsonl.gz) · [Run provenance](provenance.json) · [SFT and latent reference](../README.md) · [Reproduction script](../../../../../scripts/run_prompted_scienceworld.sh)

## Reproduce

Use the project Python environment for the frozen QA readout. From the repository root, use a separate environment for the pinned forecasting backend.

```bash
python -m venv --system-site-packages .cache/scienceworld-vllm
.cache/scienceworld-vllm/bin/python -m pip install vllm==0.10.2 transformers==4.57.6
export FORECAST_PYTHON=.cache/scienceworld-vllm/bin/python FORECAST_BACKEND=vllm FORECAST_BATCH_SIZE=128
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
scripts/run_prompted_scienceworld.sh
```
