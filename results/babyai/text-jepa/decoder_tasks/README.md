# BabyAI LLM decoder results

Frozen Text-JEPA world model (`babyai_world_model_v3`, step 6000) → trainable
projection → frozen Qwen3-4B. Same evaluation recipe as ALFWorld decoder tasks:
train on current states only; score current encodings and open-loop dynamics
rollouts against encoded endpoints and unchanged starts.

## Current-state test (exact match unless noted)

| Task | Mixed 1k | Mixed 3k |
|---|---:|---:|
| holding_correct | 0.982 | **0.991** |
| holding | 0.937 | **0.974** |
| inverse | 0.878 | **0.927** |
| dist_to_target | 0.457 | **0.479** |
| dist MAE ↓ | 1.073 | **0.931** |
| reconstruction exact | 0.000 | 0.004 |
| reconstruction word F1 | 0.309 | **0.759** |

3k mainly lifts reconstruction word F1 and further improves holding / inverse.
Exact observation match stays near zero (long egocentric strings).

## Heldout rollouts at training horizon (h=3)

Scores for the **3k** projection. Rollout should beat persistence and approach encoded.

| Measure | Encoded | Rollout | Persistence | Rollout−pers |
|---|---:|---:|---:|---:|
| holding_correct | 0.986 | **0.957** | 0.748 | **+20.9 pp** |
| holding | 0.962 | **0.925** | 0.739 | **+18.6 pp** |
| inverse | 0.921 | **0.941** | 0.420 | **+52.1 pp** |
| dist exact | 0.585 | **0.533** | 0.257 | **+27.6 pp** |
| recon word F1 | 0.746 | **0.688** | 0.617 | **+7.1 pp** |

## Takeaway

BabyAI matches the ALFWorld storyline: latents are LLM-readable; predicted
futures remain informative versus persistence. Reconstruction benefits from the
longer 3k mixed run (F1), while exact string match remains hard.

Artifacts:
- [test_scores.json](test_scores.json) (1k) · [test_scores_3k.json](test_scores_3k.json)
- [heldout_rollouts/](heldout_rollouts/) (1k) · [heldout_rollouts_3k/](heldout_rollouts_3k/)
