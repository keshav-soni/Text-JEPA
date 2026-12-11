# Mixed-task Qwen on ALFWorld

A single full-weight Qwen3-4B checkpoint generates the rollout and reads its own history. The three comparison systems use the same observation-only SFT generator and differ in how they read the generated history. Each system is evaluated on the same recorded actions and endpoint targets.

Training starts from the original Qwen checkpoint and stops at update 53, after one full pass over the 5,012 training trajectories and 13 batches of a second pass. The model sees 63,655 next-observation targets, 63,655 masked inverse examples and 63,655 state questions, within 0.6% of the 64,000 examples per family in Figure 2 projection training. State-question subtypes are sampled uniformly within trajectory batches. The comparison matches approximate example counts across task families. Qwen predicts the next observation given the action, while the Figure 2 projection reconstructs an observation from an encoded state. The two objectives use different inputs and compute.

Full-weight SFT uses fused AdamW, 128 trajectories per update, ten warmup updates to a constant learning rate of 0.00001, full-precision master weights and bfloat16 autocast. Causal cross-entropy averages over answer tokens and EOS. The three controls retain the original five-epoch observation-only SFT generator.

Inverse prompts retain preceding history and the resulting observation, omitting the explicit final command. The generator takes the recorded command to predict the observation. The state questions retain ordinary action and observation history. The new checkpoint reads its own forecasts directly. The evaluation covers 31,899 development windows from 555 trajectories in 351 games at horizons 1–10.

The WM reader uses the latest Figure 2 projector, trained with masked inverse pairs.

## Three-action forecasts

| Measure (%) | Windows | Mixed SFT, self-read | SFT, self-read | SFT + original Qwen | SFT + WM reader |
|---|---:|---:|---:|---:|---:|
| Observation word F1 | 4,341 | 87.18 | 90.29 | 90.29 | 90.29 |
| Inverse action | 4,341 | 98.41 | 18.52 | 60.17 | 67.52 |
| Agent location | 4,341 | 99.77 | 0.14 | 55.52 | 65.61 |
| Held object | 4,341 | 97.17 | 10.92 | 55.95 | 74.80 |
| Previous command validity | 4,341 | 97.74 | 40.20 | 58.14 | 97.47 |
| Object location | 4,152 | 77.75 | 0.02 | 41.18 | 39.60 |
| Previous command validity, balanced | 4,341 | 50.00 | 47.48 | 77.09 | 76.27 |

At three actions, observation word F1 for mixed-task SFT is 3.1 percentage points below observation-only SFT. On full inverse commands, mixed-task SFT scores 79.9 percentage points above the observation-only self-reader and 30.9 percentage points above the WM reader. These end-to-end differences include any change in the generated observations.

Mixed SFT answers “yes” to every command-validity question at all ten horizons. At three actions this yields 97.74% exact match because 4,243 of 4,341 commands are valid. Recall on the 98 invalid commands is zero, bringing balanced accuracy to 50%.

![All six tasks over ten rollout horizons](comparison.png)

[Report-ready vector figure](comparison.pdf) · [All metrics and paired intervals](metrics.csv) · [Raw predictions](predictions.jsonl.gz) · [Training and evaluation provenance](provenance.json)

The CSV gives fractions and paired differences. The 95% intervals use 2,000 paired bootstrap resamples of whole games at each horizon. The measures are word-overlap F1 for observations and normalized exact match for state answers and full inverse commands. Balanced validity averages the recall for valid and invalid commands.
