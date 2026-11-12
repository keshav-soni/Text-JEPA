# Matched linear probes of the expanded-corpus encoder

Completed frozen-encoder probing after **1,000 JEPA updates / 64,000 processed windows**, batch 64, peak LR 1e-3, SIGReg 50 with no batch multiplier, seed 42. The expanded encoder trained on 5,567 trajectories / 42,078 windows; the reused original encoder trained on 3,553 trajectories / 18,042 windows. Both use the same 3,553 official training games. No encoder or backbone weights were updated for this probe study.

Readout fitting and evaluation use **exactly the original 28,701 labeled states and tokenized histories**: **22,946 fitting states from 2,842 games**, **5,755 evaluation states from 711 games**. The fixed original game-disjoint 80/20 split and all oracle labels are reused byte-for-byte, not regenerated or reassigned. All these games were seen during JEPA training; this measures probe-fitting generalization within the encoders' training games, not held-out world-model generalization. No official validation/test games or new split. The original model's readouts, predictions and results are reused and independently rescored.

| Encoder | Target | Evaluation scope | States | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 | Micro positive F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original corpus encoder | holding_anything | probe_eval | 5,755 | 76.32% | 76.45% | 75.64% | 75.64% |
| Original corpus encoder | current_receptacle_types | probe_eval | 5,755 | 52.96% | 74.13% | 55.55% | 62.16% |
| Original corpus encoder | current_receptacle_types | probe_eval_at_receptacle | 5,044 | 46.47% | 74.08% | 55.59% | 62.21% |
| Expanded corpus encoder | holding_anything | probe_eval | 5,755 | 78.14% | 78.33% | 77.72% | 77.72% |
| Expanded corpus encoder | current_receptacle_types | probe_eval | 5,755 | 50.44% | 72.80% | 53.20% | 60.12% |
| Expanded corpus encoder | current_receptacle_types | probe_eval_at_receptacle | 5,044 | 43.62% | 72.75% | 53.23% | 60.18% |

The holding target is binary `holds`, checked against `holdsAny`. Receptacle targets are 27 independent type indicators joined from `atLocation` → `receptacleAtLocation` → `receptacleType`; **all co-located types are true**, all types are false at the initial no-receptacle position, and no artificial no-receptacle class is added. There are 5,044 evaluation states at a receptacle. Evaluate location mainly using positive F1 and balanced accuracy; bit accuracy is dominated by negative labels. Exact-set location accuracy requires every indicator to be correct. Holding exact-set accuracy is ordinary binary accuracy.

The original history builder retains the goal and uses 510 text tokens / 512 including special tokens. Action t and oracle labels are excluded from input H_t. RoBERTa-base and each 64-dimensional observation head are frozen in evaluation mode, with that checkpoint's saved BatchNorm statistics. The new features' per-state IDs, labels, split and token-input hashes exactly match the original feature metadata.

Each target group uses an independent **linear sigmoid** readout, no hidden layer, threshold **0.5** per output, and no argmax. Standardize features using fitting states only. Fit with CPU float64 L-BFGS / strong Wolfe, zero-initialized weights/biases, nominal maximum 300 iterations (actual counts retained), unweighted mean BCE per output summed across outputs plus `0.5 × 0.001 × ||W||²`, with unpenalized bias. No evaluation-based hyperparameter selection. Vocabulary and constant baselines use fitting labels only. This matches the original readout implementation; only checkpoint-training provenance is separated from the common probe dataset.

![Readout convergence](convergence.png)

[Metrics CSV](metrics.csv) retains every recorded line-search objective evaluation, optimizer summary, final fit/evaluation score, per-type confusion count and baseline. Probe optimizer iterations and processed-example counts are separate from encoder updates and processed windows. The plot shows unsmoothed total, BCE and weighted L2 probe losses; no encoder SIGReg term is part of the supervised readout objective. The original feature timing is a shared measurement for the earlier three-head extraction; expanded feature timing measures its single new head. Do not treat the former as a single-head timing benchmark.

State-independent accuracy baselines use only fitting labels to choose predictions. The best constant for **per-output accuracy** is the per-output majority; the best constant for **exact-set accuracy** is the most frequent complete label set. For at-receptacle evaluation, parameters use only the matching at-receptacle fitting states. These baselines are shared across both encoders.

**Holding anything — all evaluation states**

| Baseline | Per-output accuracy | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 |
| --- | ---: | ---: | ---: | ---: |
| Constant: per-output majority (No) | 53.15% | 53.15% | 50.00% | 0.00% |
| Constant: most frequent full set (No) | 53.15% | 53.15% | 50.00% | 0.00% |
| Constant: always Yes (Yes) | 46.85% | 46.85% | 50.00% | 63.80% |
| Random: independent fair coins | 50.00% | 50.00% | 50.00% | — |
| Random: independent training frequencies | 50.19% | 50.19% | 50.00% | — |
| Random: sampled training label set | 50.19% | 50.19% | 50.00% | — |

**Receptacle types — all evaluation states**

| Baseline | Per-output accuracy | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 |
| --- | ---: | ---: | ---: | ---: |
| Constant: per-output majority (empty set) | 96.59% | 12.35% | 50.00% | 0.00% |
| Constant: most frequent full set (empty set) | 96.59% | 12.35% | 50.00% | 0.00% |
| Constant: always Yes | 3.41% | 0.00% | 50.00% | 6.47% |
| Random: independent fair coins | 50.00% | 7.45e-07% | 50.00% | — |
| Random: independent training frequencies | 93.58% | 6.78% | 50.00% | — |
| Random: sampled training label set | 93.58% | 5.95% | 50.00% | — |

**Receptacle types — evaluation states at a receptacle**

| Baseline | Per-output accuracy | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 |
| --- | ---: | ---: | ---: | ---: |
| Constant: per-output majority (empty set) | 96.10% | 0.00% | 50.00% | 0.00% |
| Constant: most frequent full set (fridge) | 93.09% | 9.30% | 50.00% | 0.63% |
| Constant: always Yes | 3.90% | 0.00% | 50.00% | 7.32% |
| Random: independent fair coins | 50.00% | 7.45e-07% | 50.00% | — |
| Random: independent training frequencies | 92.73% | 2.25% | 50.00% | — |
| Random: sampled training label set | 92.73% | 5.75% | 50.00% | — |

Random rows are **exact expected accuracies**, not scores from one random draw. Independent-frequency sampling uses one Bernoulli draw per output; sampling a complete training label set preserves type co-occurrence. Exact fair-coin set accuracy is `2^-27` for location. Expected F1 is omitted because F1 is nonlinear; plugging expected counts into F1 would not give its exact expectation. Optimizing a state-independent Bernoulli probability for expected per-output accuracy reduces to the majority constant, so randomization cannot improve that optimum. Constant all-Yes scores are included to contextualize positive F1 as well as accuracy.

This is a matched, single-seed, single-split comparison of linear accessibility of holding and coarse location on the original histories. It does not establish exact-object tracking, policy performance, causal use of the representation, or world-model generalization to unseen games. Location text and short successful demonstrations may provide shortcuts. The larger JEPA training corpus changes trajectory mixture as well as size; the comparison does not isolate those factors.

Verification independently rejoins saved oracle facts, reconstructs predictions from frozen features and readout weights, checks fitting-only normalization and vocabularies, recomputes all binary confusion counts and final objectives for both encoders, and matches exported CSV values and decoded PNGs. Original data, checkpoints and experiment identities are preserved. No commits or pushes.

- [Expanded probe run, frozen source, features, readout weights, predictions and monitor receipts](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_expanded_corpus_sigreg_50).
- [Reused original probe run](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50); [fixed split](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_expanded_corpus_sigreg_50/split.json); [labels](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_expanded_corpus_sigreg_50/labelled_trajectories.jsonl).
- [Expanded encoder checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_1000_updates_sigreg_50/checkpoints/step_001000.pt); [original encoder results](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_50/README.md).
- [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/verification.json); [detailed scores](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/probe_metrics.json); [constant/random baselines](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/constant_random_baselines.json).

## Matched comparison outcome

The expanded-corpus encoder improves holding accuracy from **76.32% to 78.14% (+1.82 percentage points)** and holding balanced accuracy from **76.45% to 78.33% (+1.89 points)** on the same 5,755 evaluation states. Holding positive F1 rises from **75.64% to 77.72%**. This is 4,497 versus 4,392 correct holding predictions, or 105 more correct states.

Location readout is weaker: at-receptacle macro positive F1 falls from **55.59% to 53.23% (−2.36 percentage points)**, balanced accuracy from **74.08% to 72.75%**, and exact-set accuracy from **46.47% to 43.62%** on the same 5,044 states. Exact-set successes are 2,200 versus 2,344, or 144 fewer correct states. Across all 5,755 evaluation states, location macro F1 is **53.20% versus 55.55%**. The effect is variable-specific; this is not an across-the-board representation improvement. These are descriptive results from one encoder seed and one probe split, with states from games seen during JEPA training. No statistical-significance or unseen-game generalization claim is made.

Both new readouts completed 300 L-BFGS iterations; the maximum final absolute gradient was **1.79e-7**. Their saved objectives and confusion counts were independently recomputed. Feature extraction took **200.48 seconds on A40**, with **1.078 GiB** peak allocated GPU memory. No new encoder training, labels, states or split assignments were introduced.

[Additional independent score verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/independent_verification.json) · [Launch manifest and input/checkpoint identities](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/run.json) · [Production monitor delivery receipts](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/monitor_23811130.json).
