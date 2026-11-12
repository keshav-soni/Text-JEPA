# Linear state probes: holding anything and co-located receptacle types

Completed linear probing of frozen batch-64 encoders after 1,000 updates / 64,000 processed windows. Encoder training used all 3,553 official training trajectories. Readouts fit on **2,842 trajectories (80%)** and evaluate on **711 trajectories (20%)**, task-type-stratified and grouped by game ID, seed 42. No official validation/test data. These are games unseen by the probe during fitting but seen during JEPA training.

All original actions were replayed without an expert using the original game hashes, seed and names. Every observation, action-validity flag, reward, done and success signal matched. Original trajectories are unchanged. Each label is aligned after observation t and before action t. Initial/terminal observations and real no-ops are included. **28,701 states**: **22,946 fitting**, **5,755 evaluation**, equally weighted. **1,108 states have multiple receptacle types**; **3,553 have no receptacle**.

`holding_anything` comes from `holds`, checked against `holdsAny`. `current_receptacle_types` joins `atLocation` → `receptacleAtLocation` → `receptacleType`, strips instance IDs, and marks **every co-located type true**, as authorized by the user. There is one independent linear sigmoid yes/no output per type. The starting middle-of-room position has all type outputs false; no artificial receptacle type is added. At-receptacle scores exclude states with no true receptacle type. Raw oracle predicates and instance mappings are retained.

The input uses the original history builder and 510-token budget / 512 with special tokens; action t and oracle labels are excluded. Frozen RoBERTa token features are shared across checkpoint heads; each learned 64-dimensional observation head uses its own saved BatchNorm evaluation statistics. All encoder parameters remain frozen. Each readout is `sigmoid(W z + b)`, with no hidden layers, and independent threshold **0.5** for each output (no forced argmax). A separate readout is fitted for each encoder and target group. Training-only feature standardization; unweighted per-output mean binary cross-entropy plus `0.5 × 0.001 × ||w||²`, summed across outputs; unpenalized biases; CPU float64 L-BFGS/strong Wolfe. The nominal 300-iteration budget is checked between optimizer calls of up to five iterations; actual counts here are **83, 300, 301**, retained exactly in the CSV (one readout crossed the nominal budget by one iteration). Maximum final absolute gradient is **1.43e-07**. Fixed hyperparameters, no evaluation-based selection. The type vocabulary and per-output majority baseline use only the fitting partition.

| Encoder SIGReg | Probe | Evaluation scope | States | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 | Micro positive F1 | Best fitting-selected constant exact-set accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | holding_anything | probe_eval | 5,755 | 73.52% | 73.78% | 73.38% | 73.38% | 53.15% |
| 10 | current_receptacle_types | probe_eval | 5,755 | 47.07% | 70.47% | 49.13% | 55.94% | 12.35% |
| 10 | current_receptacle_types | probe_eval_at_receptacle | 5,044 | 40.11% | 70.42% | 49.28% | 56.10% | 9.30% |
| 25 | holding_anything | probe_eval | 5,755 | 76.54% | 76.68% | 75.89% | 75.89% | 53.15% |
| 25 | current_receptacle_types | probe_eval | 5,755 | 50.29% | 73.29% | 53.79% | 59.80% | 12.35% |
| 25 | current_receptacle_types | probe_eval_at_receptacle | 5,044 | 43.75% | 73.24% | 53.90% | 59.95% | 9.30% |
| 50 | holding_anything | probe_eval | 5,755 | 76.32% | 76.45% | 75.64% | 75.64% | 53.15% |
| 50 | current_receptacle_types | probe_eval | 5,755 | 52.96% | 74.13% | 55.55% | 62.16% | 12.35% |
| 50 | current_receptacle_types | probe_eval_at_receptacle | 5,044 | 46.47% | 74.08% | 55.59% | 62.21% | 9.30% |

State-independent accuracy baselines use only fitting labels to choose predictions. The best constant for **per-output accuracy** is the per-output majority; the best constant for **exact-set accuracy** is the most frequent complete label set. For at-receptacle evaluation, parameters use only the matching at-receptacle fitting states. These baselines are shared across all three encoders.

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

On the held-out probe partition, the highest at-receptacle macro positive F1 is 55.59% for sigreg_50; the highest holding balanced accuracy is 76.68% for sigreg_25. Candidates use identical fitting/evaluation states, encoder update counts and data exposure. Positive F1 and balanced accuracy guide this comparison because location bit accuracy is dominated by negative labels. The comparison uses one fixed split and one encoder seed; small score differences need further evidence.

For holding, exact-set accuracy is ordinary binary accuracy. For location, it requires every type decision to be correct for the state. Balanced accuracy averages positive and negative recall per output, then averages outputs; a missing class in a scoring subset contributes only its supported recall. Macro F1 averages **positive-class** F1 over the fixed trained type vocabulary (zero for undefined positive F1); micro F1 pools positive TP/FP/FN. Bit accuracy is preserved in the CSV but is dominated by negatives and should not be used alone. Per-output positive/negative supports, precision, recall, F1 and all binary confusion counts are in the CSV and detailed JSON. The majority baseline predicts each output's most common fitting value independently.

[Metrics CSV](metrics.csv) includes every recorded line-search loss evaluation, optimizer summary, final fitting/evaluation score and per-type score, with separate encoder/probe optimizer counts and processed examples/windows. [Convergence plot](convergence.png) separates total, binary cross-entropy and weighted L2 losses without smoothing; encoder SIGReg is not a component of the probe loss.
Feature-extraction timing and peak GPU memory are joint measurements for the shared backbone and all three heads; repeated candidate rows explicitly mark them as shared measurements.

![Convergence](convergence.png)

These results measure linear accessibility of inventory and coarse simulator location. They do not establish exact-object tracking, causal use of the representation, or generalization to games unseen by JEPA. Short successful demonstrations and direct location statements can provide shortcuts; this study does not isolate memory from current textual cues. Co-location can create correlated type labels, so some type outputs can be predicted through their association with another type. Consider positive F1 and balanced accuracy alongside the majority baseline, class supports and exact-set accuracy.

- [SIGReg 10: encoder checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10/checkpoints/step_001000.pt); [training recipe and logs](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_1000_updates_20261106T173145Z/sigreg_10).
- [SIGReg 25: encoder checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_25/checkpoints/step_001000.pt); [training recipe and logs](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_25).
- [SIGReg 50: encoder checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50/checkpoints/step_001000.pt); [training recipe and logs](/work/hdd/bgzj/skumar4/text-jepa/training-runs/full_corpus_sigreg_25_50_20261106T182007Z/sigreg_50).

- [Original trajectories](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2/b7df19d08971/alfworld_train.jsonl) · [Labeled copies](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/labelled_trajectories.jsonl) · [Replay summary](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/labels_summary.json)
- [Fixed split](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/split.json) · [Frozen features and token hashes](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/features)
- [Readout weights, logits and full optimization records](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/probes) · [Per-state predictions](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/predictions.csv)
- [Detailed scores and binary confusion counts](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/probe_metrics.json)
- [Constant/random baseline definitions, fitting frequencies and exact scores](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/constant_random_baselines.json)
- [Launch history, source revisions, monitor PIDs/session IDs and receipt paths](/work/hdd/bgzj/skumar4/text-jepa/probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50/run.json) · [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_10_25_50/verification.json)

Independent verification rejoined all saved oracle predicates, recomputed every prediction from features and saved weights, checked fitting-only normalization, rescored all binary confusion counts and aggregate metrics, and recomputed final objectives. Zero game overlap. Exported CSV values were reread and matched; the PNG was decoded successfully.


[Five-checkpoint probe training dynamics: updates 0/100/300/600/1000](../linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50/README.md). The final-checkpoint results above are preserved.
