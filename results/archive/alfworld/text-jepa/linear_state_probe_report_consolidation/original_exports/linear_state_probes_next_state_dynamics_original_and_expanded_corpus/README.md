# One-step next-state probes over world-model training

Evaluate the same published frozen readouts at **0, 100, 300, 600 and 1,000 updates** for **SIGReg 10 · original, SIGReg 25 · original, SIGReg 50 · original, SIGReg 50 · expanded**. Both the observation/action encoders and predictor are frozen. **No probe or world-model training, new normalization, data relabeling or split change.** Existing current-state reports retain their identities and scores.

For every saved transition, use `z_t = encoder(H_t)`, `a_t = action_encoder(action_t)`, `z_hat_next = predictor(z_t, a_t)`. Apply the existing checkpoint-specific affine readout and its original fitting-only mean/std with threshold .5. Three methods share exactly the same target labels at t+1:

- **predicted_next**: read the model's one-step predicted latent `z_hat_next`.
- **encoded_next**: read the actual next history's encoded latent `z_(t+1)`, as a matched representation reference (not a guaranteed upper bound).
- **latent_persistence**: read `z_t` unchanged and score against t+1; this tests whether dynamics help beyond copying the current latent.

There are **25,148 transitions** from the same original 3,553 official-training trajectories, with **20,104 probe-fitting transitions / 5,044 probe-evaluation transitions**, grouped by the unchanged 2,842/711 game-disjoint split. All real no-ops and terminal next states are retained. Labels align after executing action t, never before it; initial observations have no predecessor and are not next-state targets. All next-state location targets are at receptacles, so matched encoded-next location scores equal the prior at-receptacle scores exactly. Holding scores use these 5,044 targets and therefore differ from prior current-state scores over 5,755 states including initial observations.

**Variable-changing subsets** use the same evaluation trajectories: **1,679 holding changes**, **2,337 changes of the complete co-located type set**. The readouts are still the original probes, with no fitting on these subsets. Twenty-seven independent location outputs mark all co-located types true. The encoder saw these games during JEPA training; this evaluates held-out readouts within the training corpus, not unseen-environment generalization.

![Matched next-state comparison](convergence.png)

Top row: predicted-next (solid) and encoded-next (dashed) scores. Middle row: prediction minus latent-persistence score on all transitions. Bottom row: that gain only where the tested state variable changes. Negative gains mean copying the current latent performs better under the frozen readout. Each curve retains optimizer steps, processed windows and its own corpus passes in the CSV. Common corpus comparisons use updates/windows because original and expanded window populations differ (18,042 vs 42,078); no equal-epoch exposure is implied.

| Encoder | Updates | Processed windows | Holding encoded-next | Holding predicted-next | Holding persistence | Location encoded-next exact set | Location predicted-next exact set | Location persistence exact set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIGReg 10 · original | 0 | 0 | 80.69% | 46.43% | 63.68% | 41.22% | 0.00% | 19.81% |
| SIGReg 10 · original | 100 | 6,400 | 72.28% | 65.03% | 61.58% | 37.11% | 27.89% | 18.58% |
| SIGReg 10 · original | 300 | 19,200 | 72.46% | 64.23% | 61.97% | 39.81% | 35.61% | 19.15% |
| SIGReg 10 · original | 600 | 38,400 | 70.26% | 66.57% | 61.78% | 40.50% | 38.42% | 19.89% |
| SIGReg 10 · original | 1000 | 64,000 | 69.79% | 66.73% | 61.97% | 40.11% | 38.24% | 19.55% |
| SIGReg 25 · original | 0 | 0 | 80.69% | 46.43% | 63.68% | 41.22% | 0.00% | 19.81% |
| SIGReg 25 · original | 100 | 6,400 | 74.43% | 66.24% | 63.28% | 38.36% | 29.72% | 18.85% |
| SIGReg 25 · original | 300 | 19,200 | 72.94% | 68.62% | 63.78% | 42.11% | 36.36% | 20.38% |
| SIGReg 25 · original | 600 | 38,400 | 72.84% | 70.72% | 63.66% | 43.42% | 43.20% | 20.80% |
| SIGReg 25 · original | 1000 | 64,000 | 73.24% | 69.47% | 63.58% | 43.75% | 43.10% | 20.98% |
| SIGReg 50 · original | 0 | 0 | 80.69% | 46.43% | 63.68% | 41.22% | 0.00% | 19.81% |
| SIGReg 50 · original | 100 | 6,400 | 75.56% | 70.10% | 63.50% | 39.57% | 31.13% | 19.55% |
| SIGReg 50 · original | 300 | 19,200 | 73.57% | 67.07% | 63.28% | 43.40% | 40.13% | 20.80% |
| SIGReg 50 · original | 600 | 38,400 | 74.21% | 70.58% | 64.02% | 46.11% | 44.71% | 21.89% |
| SIGReg 50 · original | 1000 | 64,000 | 72.98% | 69.53% | 63.52% | 46.47% | 45.20% | 22.13% |
| SIGReg 50 · expanded | 0 | 0 | 80.69% | 46.43% | 63.68% | 41.22% | 0.00% | 19.81% |
| SIGReg 50 · expanded | 100 | 6,400 | 72.58% | 64.39% | 62.51% | 36.42% | 25.28% | 18.16% |
| SIGReg 50 · expanded | 300 | 19,200 | 74.92% | 71.29% | 63.68% | 41.28% | 37.81% | 19.77% |
| SIGReg 50 · expanded | 600 | 38,400 | 74.70% | 72.44% | 64.20% | 43.40% | 40.62% | 21.02% |
| SIGReg 50 · expanded | 1000 | 64,000 | 75.06% | 73.43% | 64.25% | 43.62% | 42.62% | 21.11% |

**Changed-variable evaluation at update 1,000**

| Encoder | Holding encoded-next | Holding predicted-next | Holding persistence | Location encoded-next exact set | Location predicted-next exact set | Location persistence exact set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIGReg 10 · original | 47.59% | 38.36% | 24.54% | 26.27% | 24.43% | 3.29% |
| SIGReg 25 · original | 51.82% | 44.97% | 22.28% | 29.48% | 28.37% | 2.87% |
| SIGReg 50 · original | 52.17% | 47.89% | 22.75% | 33.03% | 31.75% | 2.05% |
| SIGReg 50 · expanded | 55.99% | 54.68% | 21.14% | 30.00% | 28.41% | 2.61% |

Constant/random baselines are selected only from the matching **probe-fitting next-state labels**. Their target distribution differs from all current states because initial observations are excluded. Holding's training-majority next-state constant predicts Yes and scores **53.45%**; the training-modal full location set scores **9.30%**. CSV baseline records include exact random-accuracy expectations and all/changed scopes; expected nonlinear F1 is omitted. The persistence baseline is the same learned readout applied to the current latent, not an oracle copy of true state labels.

Step zero reconstructs the original **full** seed-42 model, with pretrained frozen RoBERTa and random observation/action heads and transition MLP. Its observation head is tensor-equal to the prior reconstructed head; original pre-update prediction diagnostics also match. The same initial state and readout are shared across configurations. For trained points, action encoder, observation head and predictor come from the same saved checkpoint. Frozen model/data code is copied from the original study, so unrelated later training-source changes do not alter this inference protocol.

[Metrics CSV](metrics.csv) contains all aggregate/per-type next-state metrics and binary confusion counts, methods, scopes, changed-state subsets, checkpoint/exposure identities and collected timing/memory diagnostics. This study performs no supervised fitting; original readout fitting records remain at the source probe paths. [Raw predictions, action latents and transition weights](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/predictions) are preserved for CPU rescoring. All source inputs/probe files retain their recorded SHA-256 values. The residual MLP is independently checked with NumPy and exact-erf GELU on 64 fixed transitions per checkpoint; every saved readout logit, score and confusion count is independently recomputed from cached latents and frozen readout weights. The complete 20-point four-curve grid is verified before publication.

These diagnostics measure one-step semantic accessibility under fixed linear probes. An imperfect encoded-next reference can limit interpretation of low prediction scores, while prediction may occasionally decode better than the encoded reference. Co-location, short successful demonstrations, the 0.5 threshold, linear decodability and a single seed/split limit conclusions about action understanding or control performance. Changed-transition gains help distinguish actual state updating from dataset persistence, without changing the evaluation protocol.

- [Parent current-state study](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50/README.md)
- [Parent current-state study](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/linear_state_probes_training_dynamics_original_and_expanded_corpus/README.md)
- [Run manifest, frozen source, checkpoint/probe hashes and monitor records](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/run.json)
- [Causal transition identities and actions](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/transitions.jsonl) · [Counts/change rates](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/transition_summary.json)
- [Detailed next-state scores](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/next_state_scores.json) · [Fitting-selected baselines](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/next_state_baselines.json)
- [Full step-zero reconstruction and validation](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/initialization_validation.json)
- [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/verification.json)
