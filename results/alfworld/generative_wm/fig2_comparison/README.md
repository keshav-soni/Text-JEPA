# BERT-WM and three generative Qwen world models on ALFWorld

The comparison uses the 140 official valid_seen games evaluated in Figure 2. Each model starts from the same recorded prefix and follows the same recorded actions over horizons 1–10. All scores use the same endpoint references and eligible windows at each horizon.

- **BERT-WM** uses the 6,000-update latent dynamics checkpoint and the Figure 2 projection trained for 3,000 updates on observed states, including command-masked inverse pairs. The rollout generates the latent that is decoded for observation and state questions.
- **Zero-shot** uses original Qwen3-4B to forecast observations and answer questions directly from its generated history.
- **ICL** uses the same Qwen checkpoint and three complete, fixed training trajectories in the environment prompt (seed 42). It uses the same direct QA prompt as zero-shot.
- **Mixed-QA SFT** uses one Qwen3-4B checkpoint for forecasting and answering. Its 53 full-weight updates used 63,655 examples each of next-observation prediction, state QA and masked inverse action. The Figure 2 projection saw 64,000 draws per family.

The generative models use greedy decoding with thinking disabled and limits of 387 observation tokens and 192 answer tokens. The three generative systems each read their own forecasts. No held-out trajectory was used as an ICL example.

## Three-action results

| Measure (%) | Windows | BERT-WM | Zero-shot | ICL | Mixed-QA SFT |
|---|---:|---:|---:|---:|---:|
| Observation word F1 | 672 | 67.64 | 54.10 | 73.06 | 79.05 |
| Inverse action, observed feedback | 672 | 53.87 | 42.86 | 42.86 | 88.10 |
| Agent location | 672 | 71.13 | 55.06 | 50.30 | 93.15 |
| Held object | 672 | 55.36 | 38.54 | 35.86 | 96.13 |
| Previous command validity | 672 | 87.80 | 71.28 | 58.63 | 88.10 |
| Object location | 672 | 55.36 | 27.53 | 30.06 | 82.59 |
| Previous command validity, balanced | 672 | 49.83 | 76.67 | 73.82 | 50.00 |
| Inverse action, rollout evidence | 672 | 9.97 | 51.04 | 48.36 | 98.07 |

## Inverse-action evidence

The main inverse panel follows Figure 2. All four models receive the observed predecessor history and resulting observed feedback. The intervening command is withheld. BERT-WM receives projected states, and Qwen receives text. Horizon determines which endpoints are eligible. Zero-shot and ICL coincide because they use the same QA prompt and base weights on these identical inputs.

The auxiliary rollout row uses the previously established rollout protocol for each model. In BERT-WM the last action vector is zeroed before predicting the successor. In Qwen the recorded command is used to generate feedback and then omitted from the inverse reader prompt. The generated observation can retain clues to that command. These auxiliary scores depend on different information during successor generation.

## All horizons

![Six ALFWorld tasks over rollout horizons](comparison.png)

[Vector figure](comparison.pdf) · [Scores and paired intervals](metrics.csv) · [Matched predictions](paired_predictions.jsonl.gz) · [Provenance](provenance.json)

The CSV reports scores as fractions and each Qwen-minus-BERT difference in percentage points. The 95% intervals resample whole games 2,000 times within each horizon for these checkpoints. Balanced validity averages the recalls of valid and invalid commands and requires both classes. The eligible set gets smaller with horizon, with just five games at horizon ten.
