# Generative ScienceWorld world model

Qwen3-4B was fine-tuned to generate the next ScienceWorld observation from public interaction history and the executed command. Both models were evaluated on the same 94 held-out variations across six tasks. After each forecast starts, the generative model receives the recorded expert actions and feeds its own observations back into the next step.

At three actions, the generative WM reproduced 90.9% of full observations exactly, compared with 22.0% for the latent WM and decoder. At ten actions, the generative model still matched 88.5% of full observations. With the same frozen question-answering readout, the largest three-step difference between models was 3.3 percentage points.

The matched zero-shot and three-shot evaluations cover the same test windows. Three demonstrations raised three-step observation word F1 from 81.9% to 93.9%. [Prompted baseline results](prompted/README.md) · [Ten-horizon comparison](prompted/test_rollouts.png)

## Three-step test results

Observation reconstruction uses whitespace word F1. The other four rows use exact accuracy. The final column gives the generative score minus the latent forecast score in percentage points with a 95% interval from 2,000 paired resamples of whole test variations.

| Task | Windows | Unchanged start | Latent WM + decoder | Generative SFT | Encoded endpoint | Difference [95% interval], pp |
|---|---:|---:|---:|---:|---:|---:|
| Observation word F1 | 4,358 | 11.6% | 68.1% | 98.3% | 64.3% | +30.2 [+27.2, +33.1] |
| Agent room | 4,358 | 77.1% | 88.7% | 87.9% | 87.9% | -0.8 [-1.2, -0.4] |
| Carried items besides orange | 4,358 | 82.2% | 95.2% | 93.7% | 94.5% | -1.5 [-2.6, -0.6] |
| Temperature in °C | 1,231 | 3.6% | 27.2% | 30.5% | 31.6% | +3.3 [+0.5, +6.1] |
| Full preceding command | 4,358 | 2.0% | 23.8% | 24.4% | 24.5% | +0.6 [+0.1, +1.1] |

The observation score compares the generative model’s text directly with the recorded observation. For room, inventory, temperature and inverse actions, the comparison uses a common frozen readout. The generative forecasts first pass through ModernBERT to encode their histories. Both forecast representations then use the original ScienceWorld MLP and frozen Qwen decoder. The unchanged-start and encoded-endpoint columns reproduce the existing latent readout controls.

![Scores across one to ten recorded actions](test_rollouts.png)

## What the scores measure

| Three-step diagnostic | Windows | Latent WM + decoder | Generative SFT |
|---|---:|---:|---:|
| Room changed | 930 | 63.2% | 63.4% |
| Inventory set changed | 795 | 82.1% | 82.8% |
| Exact command already seen in training | 1,833 | 56.5% | 57.9% |
| Exact command unseen in training | 2,525 | 0 of 2,525 | 1 of 2,525 |
| Inverse verb | 4,358 | 82.4% | 79.0% |
| Full observation exact | 4,358 | 22.0% | 90.9% |
| Observations under 50 words, word F1 | 4,079 | 71.6% | 99.1% |
| Observations of at least 50 words, word F1 | 279 | 16.5% | 85.6% |

The two-state inverse readout receives the preceding and final state embeddings. Its single-successor control scores 6.5% on the generative histories and 6.8% on the latent rollouts. The executed action appears in the publicly supplied history, so this evaluates command recovery.

For thermometer questions, the shared readout's numeric coverage is 100.0% on the generative rollouts and 100.0% on latent rollouts. Mean absolute errors on numeric outputs are 42.67 °C and 43.55 °C, respectively. A second diagnostic extracts the number directly from a generated thermometer observation, counting missing readings as misses. This scores 83.5% for the generative WM and 14.9% for the latent observation decoder.

## Training and test protocol

The run started from the same pinned Qwen3-4B snapshot as the latent decoder. All 4,022,468,096 model parameters were trained. Each of the five passes used all 1,056 training trajectories from 410 variations and all 39,864 recorded transitions. The training objective was causal next-token cross-entropy on the next observation tokens and their EOS alone. The goal, initial observation, history, and commands were inputs. The run used no state labels or inverse-action answers for SFT.

Following ALFWorld, optimization used FP32 parameters and AdamW moments, BF16 autocast, gradient checkpointing, batch 128 trajectories (microbatch 2), gradient norm clipping at 100, zero weight decay, and LR 0.00001 after ten warmup updates. Each epoch contained 1,855,324 input tokens and 837,293 supervised tokens. Nine updates per epoch gave 45 updates in total. A fixed 11-trajectory diagnostic sampled up to two dev variations per task. Epoch five was specified before test scoring. Results use seed 42.

| Epoch | Optimizer updates | Train token CE | Dev diagnostic token CE |
|---:|---:|---:|---:|
| 0 | 0 | — | 1.2628 |
| 1 | 9 | 0.8330 | 0.2920 |
| 2 | 18 | 0.1640 | 0.0699 |
| 3 | 27 | 0.0391 | 0.0400 |
| 4 | 36 | 0.0167 | 0.0345 |
| 5 | 45 | 0.0088 | 0.0333 |

Test uses 41,230 open-loop forecasts across horizons 1–10. At every start the model sees the genuine history through that frame. Only recorded actions and generated feedback are appended after the start. Generation was greedy with thinking disabled, capped at 387 tokens for each observation and 32 tokens for readout answers. The 196,927 matched task/window rows include horizon zero. At zero the observation is supplied verbatim and QA reuses the measured encoded-current control. The figure therefore shows horizons 1–10.

[Full metrics and counts](metrics.csv) · [Paired three-step intervals](generative_vs_latent_h3.json) · [Joined predictions](predictions.jsonl.gz) · [Training metrics](training.json) · [Hashes](provenance.json) · [Phase-change decoder reference](../../text-jepa/phase_change/decoder/README.md)

## Reproduce

From the repository root, use the prepared phase-change decoder bundle and its frozen decoder. New SFT runs can use their own output directory. The forecast checkpoint contains the model weights, while tokenization uses the identical pinned base snapshot.

```bash
source env-train.sh
export HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r=runs/scienceworld_phase/generative
d=data/decoder_tasks/scienceworld_phase
python scripts/train_generative_alfworld.py --data "$d" --out "$r/sft" --micro 2
python scripts/run_generative_alfworld.py --data "$d" --model "$r/sft/epoch_5" --out "$r/test" --split test --batch-size 48
python scripts/read_generative_scienceworld.py --forecasts "$r/test" --out "$r/reader_shared"
python scripts/score_generative_scienceworld.py --run "$r"
```

[Local epoch-five checkpoint](../../../../runs/scienceworld_phase/generative/sft/epoch_5/) · [Training and evaluation data](../../../../data/decoder_tasks/scienceworld_phase/README.md)
