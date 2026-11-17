# Linear state probes: current state and predicted next state

**SIGReg 10 · original, SIGReg 25 · original, SIGReg 50 · original, SIGReg 50 · expanded**, frozen at world-model updates **0, 100, 300, 600 and 1,000**. This folder combines the original final-checkpoint study, current-state training dynamics and next-state evaluation for these same runs. Existing run identities, measurements, checkpoints and split are preserved; this is a report consolidation, not a new experiment.

![Current and next-state checkpoint comparison](convergence.png)

Rows show current-state readout scores; predicted-next (solid) versus encoded-next (dashed); prediction gain over copying the current latent on all transitions; and that gain where the relevant label changes. Colors identify configurations in the first row. Lines connect measured points without smoothing. Location panels show exact-set accuracy and positive macro F1; bit accuracy and balanced accuracy remain in the [CSV](metrics.csv). Negative-label imbalance makes bit accuracy alone misleading. Constant baselines in the next-state row use only fitting labels; the F1 line is the always-Yes constant, not a selected F1 optimum.

**Data and labels.** The same 3,553 official-training trajectories are split 80/20 by game, stratified by task type, seed 42: 2,842 fitting / 711 evaluation trajectories, with no overlap. Current-state probes use 22,946 fitting / 5,755 evaluation states. Next-state evaluation uses 20,104 fitting / 5,044 evaluation transitions. These games were seen during JEPA training: this tests held-out readouts within the training corpus, not unseen-environment generalization. No official validation/test episodes are used.

Labels were obtained by exact replay of the saved trajectories, preserving originals. Holding comes from oracle inventory predicates; receptacle types join agent location, co-located receptacles and their types. All **27 co-located type outputs** can independently be true; no-receptacle states have all outputs false. Histories use the original 510-token budget (512 with special tokens), excluding action t and oracle labels. Current-state labels align to H_t before action t. Next-state labels align to H_(t+1) after action t, retaining terminal targets and real no-ops.

**Models and readouts.** Batch 64, peak world-model LR .001, warmup/cosine schedule, 1,000 updates, seed 42; SIGReg has no batch multiplier. Original and expanded corpora contain 18,042 and 42,078 training windows. At update 1,000 each has processed 64,000 windows: 3.547 original-corpus passes versus 1.521 expanded-corpus passes. Common-corpus plots use effective epochs plus optimizer updates; mixed-corpus plots use updates plus processed windows. Each curve's own effective epochs remain in the CSV.

Frozen pretrained RoBERTa feeds a checkpoint-specific 64-dimensional observation head, with saved BatchNorm evaluation statistics. At each checkpoint the existing linear sigmoid readouts use fitting-only mean/std, independent threshold .5, unweighted per-output mean BCE summed over outputs plus `0.5 × .001 × sum(W²)`, unpenalized bias, CPU float64 L-BFGS/strong Wolfe. Nominal maximum 300 iterations is checked between calls of up to five iterations; actual counts and every saved optimizer/line-search measurement are retained. No evaluation-based hyperparameter selection. The shared step-zero trainable heads/predictor are reconstructed under seed 42 and verified against original initial diagnostics; RoBERTa is pretrained, so this is not an entirely random network. Completed step-1,000 readouts are reused.

**Next-state methods.** Use the same checkpoint's observation encoder, action encoder and residual predictor to compute `z_hat_(t+1) = predictor(z_t, action_encoder(a_t))`. Apply the existing current-state readout and its unchanged normalization to (1) predicted next latent, (2) actual encoded next latent, and (3) current latent copied unchanged (latent persistence), scoring all three against the same next-state labels. No probes or world models are fitted for next-state evaluation. Encoded-next is a matched reference, not a guaranteed upper bound. Changed-only subsets contain 1,679 holding changes / 2,337 full location-set changes; readouts are not refitted on these subsets.

Current holding below uses all 5,755 evaluation states. Current location uses the 5,044 at-receptacle states; matched encoded-next location agrees exactly. Next-state holding uses 5,044 transitions, excluding initial states, so compare predicted/encoded/persistence within that matched group rather than subtracting current holding scores directly.

| Encoder | Updates | Windows | Current holding | Current location exact set | Next holding predicted | Next holding encoded | Next holding persistence | Next location predicted exact set | Next location encoded exact set | Next location persistence exact set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIGReg 10 · original | 0 | 0 | 83.08% | 41.22% | 46.43% | 80.69% | 63.68% | 0.00% | 41.22% | 19.81% |
| SIGReg 10 · original | 100 | 6,400 | 75.71% | 37.11% | 65.03% | 72.28% | 61.58% | 27.89% | 37.11% | 18.58% |
| SIGReg 10 · original | 300 | 19,200 | 75.86% | 39.81% | 64.23% | 72.46% | 61.97% | 35.61% | 39.81% | 19.15% |
| SIGReg 10 · original | 600 | 38,400 | 73.94% | 40.50% | 66.57% | 70.26% | 61.78% | 38.42% | 40.50% | 19.89% |
| SIGReg 10 · original | 1000 | 64,000 | 73.52% | 40.11% | 66.73% | 69.79% | 61.97% | 38.24% | 40.11% | 19.55% |
| SIGReg 25 · original | 0 | 0 | 83.08% | 41.22% | 46.43% | 80.69% | 63.68% | 0.00% | 41.22% | 19.81% |
| SIGReg 25 · original | 100 | 6,400 | 77.58% | 38.36% | 66.24% | 74.43% | 63.28% | 29.72% | 38.36% | 18.85% |
| SIGReg 25 · original | 300 | 19,200 | 76.28% | 42.11% | 68.62% | 72.94% | 63.78% | 36.36% | 42.11% | 20.38% |
| SIGReg 25 · original | 600 | 38,400 | 76.19% | 43.42% | 70.72% | 72.84% | 63.66% | 43.20% | 43.42% | 20.80% |
| SIGReg 25 · original | 1000 | 64,000 | 76.54% | 43.75% | 69.47% | 73.24% | 63.58% | 43.10% | 43.75% | 20.98% |
| SIGReg 50 · original | 0 | 0 | 83.08% | 41.22% | 46.43% | 80.69% | 63.68% | 0.00% | 41.22% | 19.81% |
| SIGReg 50 · original | 100 | 6,400 | 78.58% | 39.57% | 70.10% | 75.56% | 63.50% | 31.13% | 39.57% | 19.55% |
| SIGReg 50 · original | 300 | 19,200 | 76.84% | 43.40% | 67.07% | 73.57% | 63.28% | 40.13% | 43.40% | 20.80% |
| SIGReg 50 · original | 600 | 38,400 | 77.39% | 46.11% | 70.58% | 74.21% | 64.02% | 44.71% | 46.11% | 21.89% |
| SIGReg 50 · original | 1000 | 64,000 | 76.32% | 46.47% | 69.53% | 72.98% | 63.52% | 45.20% | 46.47% | 22.13% |
| SIGReg 50 · expanded | 0 | 0 | 83.08% | 41.22% | 46.43% | 80.69% | 63.68% | 0.00% | 41.22% | 19.81% |
| SIGReg 50 · expanded | 100 | 6,400 | 75.97% | 36.42% | 64.39% | 72.58% | 62.51% | 25.28% | 36.42% | 18.16% |
| SIGReg 50 · expanded | 300 | 19,200 | 78.02% | 41.28% | 71.29% | 74.92% | 63.68% | 37.81% | 41.28% | 19.77% |
| SIGReg 50 · expanded | 600 | 38,400 | 77.83% | 43.40% | 72.44% | 74.70% | 64.20% | 40.62% | 43.40% | 21.02% |
| SIGReg 50 · expanded | 1000 | 64,000 | 78.14% | 43.62% | 73.43% | 75.06% | 64.25% | 42.62% | 43.62% | 21.11% |

**Constant/random holding baselines on matched next targets** (selected/parameterized only from fitting transitions; random scores are exact expectations):

| Baseline | Next-state evaluation accuracy |
| --- | ---: |
| constant_majority_bits | 53.45% |
| constant_modal_set | 53.45% |
| constant_all_yes | 53.45% |
| uniform_independent_random | 50.00% |
| training_prior_independent_random | 50.25% |
| training_set_random | 50.25% |

Current-state holding's fitting-majority constant predicts No (53.15% evaluation accuracy); next-state holding's fitting-majority constant predicts Yes (53.45%), because initial non-holding states are excluded. For location, distinguish per-output-majority bit accuracy from the training-modal complete-set exact accuracy. The CSV retains constant and random baselines separately for current/next targets and all/changed scopes; expected nonlinear random F1 is not invented.

[Metrics CSV](metrics.csv) retains every selected source CSV row and value, including final-checkpoint scores, readout loss/optimizer records, per-type confusion counts, constant/random baselines, representation health and collected timing/memory diagnostics. `analysis`, `target_alignment`, `configuration`, `source_experiment`, and `source_csv_row` distinguish components and reused endpoint measurements. Repeated endpoints reflect reuse, not independent trials. Readout losses are supervised-probe losses, not world-model losses. No missing measurements or intermediate scores are interpolated.

All next-state logits, scores and confusion counts were independently recomputed. NumPy residual-MLP checks cover 64 fixed transitions per physical checkpoint; the 20 displayed points share 17 physical checkpoint/readout pairs. Source feature, checkpoint and readout hashes are verified. Single seed/split, textual shortcuts, imperfect linear decodability, a fixed threshold, one-step prediction and the changed demonstration mixture limit interpretation; these are diagnostics, not control-success scores.

**Provenance and preserved earlier exports**

- current_state_final: [preserved report](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_holding_receptacle_sigreg_10_25_50/README.md) · [original figure](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_holding_receptacle_sigreg_10_25_50/convergence.png)
- current_state_final: [preserved report](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_expanded_corpus_sigreg_50/README.md) · [original figure](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_expanded_corpus_sigreg_50/convergence.png)
- current_state_dynamics: [preserved report](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_training_dynamics_original_and_expanded_corpus/README.md) · [original figure](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_training_dynamics_original_and_expanded_corpus/convergence.png)
- next_state_dynamics: [preserved report](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/README.md) · [original figure](../../../../../../archive/alfworld/text-jepa/linear_state_probe_report_consolidation/original_exports/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/convergence.png)
- [Next-state run, checkpoint/readout paths and persistent monitor receipts](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/run.json)
- [Current-state original dynamics](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50/run.json) · [Expanded dynamics](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_training_dynamics_original_and_expanded_corpus/run.json)
- [Next-state independent verification](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/publication_verified.json)
- [Consolidation verification and source hashes](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus/report_consolidation/verification.json)

The earlier reports and figures remain in the archive. This folder is the canonical current/next-state report for this configuration collection.

## Related reports

- [Matched SIGReg-50 corpus probe comparison](../README.md)
- [Parent corpus training comparison](../../README.md)
