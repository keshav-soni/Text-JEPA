# Experiment results

- [ALFWorld / Text-JEPA: public trajectory source audit](alfworld/text-jepa/public_trajectory_source_audit/README.md) — AgentTraj-L and AgentInstruct admission/overlap audit; 2,156 new replay candidates, no training data added.

- [ALFWorld / Text-JEPA: unscaled SIGReg sweep](alfworld/text-jepa/lr_batch_sigreg_weights_1_10/README.md) — 8 candidates, batches [32, 64], with per-candidate curves and raw metrics.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_1](alfworld/text-jepa/full_corpus_1000_updates_sigreg_1/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_10](alfworld/text-jepa/full_corpus_1000_updates_sigreg_10/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_comparison](alfworld/text-jepa/full_corpus_1000_updates_sigreg_comparison/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_25](alfworld/text-jepa/full_corpus_1000_updates_sigreg_25/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_50](alfworld/text-jepa/full_corpus_1000_updates_sigreg_50/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_10_25_50_comparison](alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_25_50_comparison/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_10_batch_128](alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_batch_128/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: full_corpus_1000_updates_sigreg_10_batch_64_128_comparison](alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_batch_64_128_comparison/README.md) — full-corpus, 1,000 updates per setting.
- [ALFWorld / Text-JEPA: expanded Agent-G2 + AgentTraj-L corpus](alfworld/text-jepa/agentg2_agenttraj_l_training_expansion/README.md) — 230 new verified trajectories; 20,095 total K=3 windows.
- [ALFWorld / Text-JEPA: AgentTraj-L corpus with explicit placement translation](alfworld/text-jepa/agentg2_agenttraj_l_placement_translation_expansion/README.md) — 2,014 total new trajectories; 42,078 K=3 windows.
- [ALFWorld / Text-JEPA: expanded_corpus_1000_updates_sigreg_50](alfworld/text-jepa/expanded_corpus_1000_updates_sigreg_50/README.md) — identical SIGReg-50 recipe; original versus expanded trajectory corpus.
- [ALFWorld / Text-JEPA: original_vs_expanded_corpus_1000_updates_sigreg_50](alfworld/text-jepa/original_vs_expanded_corpus_1000_updates_sigreg_50/README.md) — identical SIGReg-50 recipe; original versus expanded trajectory corpus.

- Linear state probes: consolidated current-state, next-state, and checkpoint dynamics (training trajectories only):
- [ALFWorld / Text-JEPA: expanded_corpus_1000_updates_horizon_mean_sigreg_50](alfworld/text-jepa/expanded_corpus_1000_updates_horizon_mean_sigreg_50/README.md) — full-corpus, 1,000 updates per setting.

- Linear state probes: consolidated current-state, next-state, and checkpoint dynamics (training trajectories only):
  - [SIGReg 10 · original](alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_10/README.md)
  - [SIGReg 25 · original](alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_25/README.md)
  - [SIGReg 50 · original](alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_50/README.md)
  - [SIGReg 50 · expanded](alfworld/text-jepa/linear_state_probes_expanded_corpus_sigreg_50/README.md)
  - [SIGReg 10 · original, SIGReg 25 · original, SIGReg 50 · original](alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_10_25_50/README.md)
  - [SIGReg 50 · original, SIGReg 50 · expanded](alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/README.md)
  - [SIGReg 10 · original, SIGReg 25 · original, SIGReg 50 · original, SIGReg 50 · expanded](alfworld/text-jepa/linear_state_probes_original_and_expanded_corpus/README.md)
- [ALFWorld / Text-JEPA: expanded_corpus_3000_updates_horizon_mean_sigreg_50](alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50/README.md) — full-corpus, 3,000 updates per setting.
- [ALFWorld / Text-JEPA: expanded_corpus_3000_updates_horizon_mean_sigreg_75](alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_75/README.md) — full-corpus, 3,000 updates per setting.
- [ALFWorld / Text-JEPA: expanded_corpus_3000_updates_horizon_mean_sigreg_100](alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_100/README.md) — full-corpus, 3,000 updates per setting.
- [ALFWorld / Text-JEPA: expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison](alfworld/text-jepa/expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison/README.md) — full-corpus, 3,000 updates per setting.

- [ALFWorld / Text-JEPA: single-token frozen Qwen3-4B observation reconstruction](alfworld/text-jepa/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/README.md) — completed 1,000-update adapter pilot; current/future reconstruction and shuffled, constant, and persistence controls; training diagnostics only.

- [ALFWorld / Text-JEPA: single_token_qwen3_4b_frozen_roberta_current_only_pilot](alfworld/text-jepa/single_token_qwen3_4b_frozen_roberta_current_only_pilot/README.md) — current-state reconstruction; training diagnostics only.

- [ALFWorld / Text-JEPA: single_token_qwen3_4b_frozen_roberta_vs_wm_current_reconstruction](alfworld/text-jepa/single_token_qwen3_4b_frozen_roberta_vs_wm_current_reconstruction/README.md) — current-state reconstruction; training diagnostics only.
- [ALFWorld / Text-JEPA: expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50](alfworld/text-jepa/expanded_corpus_3000_updates_state_768_action_64_predictor_1024_sigreg_50/README.md) — full-corpus, 3,000 updates per setting.
- [ALFWorld / Text-JEPA: expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison](alfworld/text-jepa/expanded_corpus_3000_updates_state_64_768_predictor_capacity_comparison/README.md) — matched state/predictor capacity comparison.
