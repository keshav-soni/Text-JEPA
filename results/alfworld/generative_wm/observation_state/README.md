# ALFWorld observation and state evaluation

BERT-WM uses the action-conditioned forecast from the observation/state projector. Zero-shot, three-trajectory ICL and full-weight mixed SFT each answer from their own generated histories. ICL includes training demonstrations in the forecast prompt. All three use the same direct QA prompt. Qwen SFT saw 96,000 next observations and 96,000 state answers.

All methods use the same eligible held-out windows through horizon 7. Figure scores use observation word F1 and exact state answers. The CSV records window counts, number of games or variations, and paired 95% intervals from 2,000 resamples of whole games or variations.

[Vector figure](alfworld_generative_wm_comparison.pdf) · [Per-horizon scores](metrics.csv) · [Figure provenance](figure_provenance.json)

## Three-action results

| Task | Windows | BERT-WM | Zero-shot | ICL (3 trajectories) | SFT |
|---|---:|---:|---:|---:|---:|
| Observation reconstruction (F1) | 672 | 68.4% | 54.1% | 73.1% | 79.2% |
| Agent location | 672 | 67.9% | 55.1% | 50.3% | 96.4% |
| Held object | 672 | 66.7% | 38.5% | 35.9% | 89.7% |
| Previous command validity | 672 | 87.5% | 71.3% | 58.6% | 84.8% |
| Object location | 672 | 56.1% | 27.5% | 30.1% | 79.2% |

## Training and evaluation records

Full-weight Qwen3-4B SFT started from the base checkpoint and ran for 81 optimizer updates. Two shuffled training passes supplied 95,522 recorded transitions. A partial third pass supplied the final 478. State questions were sampled uniformly by subtype within each trajectory batch. The run used fused AdamW with a peak learning rate of 0.00001, a 10-update warmup, and up to 128 trajectories per update.

The same SFT checkpoint forecast the observations and answered the state questions from its own generated history. The zero-shot and ICL curves reuse their saved predictions on the matching test windows. All 35 BERT-WM scores match the corresponding rollout scores in Figure 2.

[Training configuration](../../../../runs/alfworld_observation_state_sft/model/config.json) · [Checkpoint counts](../../../../runs/alfworld_observation_state_sft/model/final/metrics.json) · [SFT evaluation configuration](../../../../runs/alfworld_observation_state_sft/test/config.json) · [Paired predictions](paired_predictions.jsonl.gz) · [Figure 2 training bundle](../../text-jepa/decoder_tasks/observation_state/README.md)
