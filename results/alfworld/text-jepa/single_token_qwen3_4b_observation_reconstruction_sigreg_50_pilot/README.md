# Single-token observation reconstruction pilot

Frozen expanded-corpus horizon-mean SIGReg50 Text-JEPA at update3000 maps its 64-dimensional encoded/predicted states through a trained 64→256→GELU→2560 MLP into exactly one continuous input token for frozen Qwen3-4B. Thinking is disabled. Only raw latest observations and the assistant terminator are supervised; goal/history/actions are not given to the decoder.

Full official-training corpus: 5567 trajectories, 58779 encoded states, 42078 three-step windows. No held-out split. These are **training-only diagnostics**, not unseen-game generalization or control success. Seed42; 1000 adapter updates; batch64; 64000 examples, half encoded current and half predicted, balanced across horizons1–3. AdamW LR.001, 100-update warmup/cosine to1e-5, weight decay.01, clip1. BF16 frozen LLM and FP32 adapter. Fixed encoded-state normalization; no WM or LLM finetuning. No SIGReg objective is trained in this adapter experiment.

[Metrics](metrics.csv) · [Convergence](convergence.png) · [Original run and adapter checkpoint](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot) · [WM checkpoint](/work/hdd/bgzj/skumar4/text-jepa/training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50/checkpoints/step_003000.pt) · [Manifest](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/run.json) · [Generated observations and control JSON](/work/hdd/bgzj/skumar4/text-jepa/decoder-runs/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot) · [Verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/verification.json)

![Convergence](convergence.png)

## Qualitative reconstruction examples

[Read the examples](examples.md) · [Download the example CSV](examples.csv). These contain 24 selected targets and 108 saved final-update reconstructions: encoded current states, predicted future states at horizons 1–3, shuffled states, constant corpus mean states, and matched encoded-target/persistence references. Each target includes ground truth and unedited generated text; future examples also include the starting observation and action sequence. The constant control is the mean encoded state, not a random vector. All examples are training-corpus diagnostics.

Each panel includes the first four saved examples, the first additional exact reconstruction, and the highest-word-F1 additional non-exact reconstruction. This illustrative selection does not replace the full-panel scores below. Source identities, scores, shuffled-input mappings, and verbatim export were checked against the original records. [Export verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/examples_verification.json) · [Reproducible export script](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/export_examples.py).

## Final fixed-panel diagnostics

Each state type uses 256 fixed sampled training examples. Generation is greedy; controls use the same adapter. Shuffled embeddings are a cyclic derangement within each panel. Encoded-target and persistence controls use matching future targets.

| State type | Control | CE | Exact match | Word F1 |
| --- | --- | ---: | ---: | ---: |
| current | correct | 0.5617 | 12.500% | 0.4993 |
| current | shuffled | 1.4614 | 0.391% | 0.2839 |
| current | constant | 1.8100 | 0.000% | 0.0507 |
| future_1 | correct | 0.4713 | 17.578% | 0.5682 |
| future_1 | shuffled | 1.4588 | 1.172% | 0.2740 |
| future_1 | constant | 1.8135 | 0.000% | 0.0389 |
| future_1 | encoded_target | 0.4573 | 17.188% | 0.5517 |
| future_1 | persistence | 0.6759 | 3.125% | 0.3786 |
| future_2 | correct | 0.4124 | 13.672% | 0.5513 |
| future_2 | shuffled | 1.4659 | 0.391% | 0.2867 |
| future_2 | constant | 1.8527 | 0.000% | 0.0352 |
| future_2 | encoded_target | 0.4116 | 12.891% | 0.5326 |
| future_2 | persistence | 0.7722 | 1.172% | 0.3677 |
| future_3 | correct | 0.4642 | 11.719% | 0.5306 |
| future_3 | shuffled | 1.5327 | 0.391% | 0.2859 |
| future_3 | constant | 1.8890 | 0.000% | 0.0334 |
| future_3 | encoded_target | 0.4442 | 16.406% | 0.5585 |
| future_3 | persistence | 0.8516 | 1.562% | 0.3330 |

## Interpretation and limitations

Compare correct versus shuffled/constant prefixes to assess state dependence; teacher-forced loss alone benefits from observation templates and preceding ground-truth tokens. Compare predicted states to matched encoded-target and persistence inputs. A single token and a frozen decoder may limit reconstruction; a trained nonlinear adapter may compensate for systematic WM errors. This pilot samples from the full corpus without guaranteeing every pair is visited. Exact match penalizes wording differences; word overlap does not establish semantic correctness. No new question-answer labels or evaluation protocol are introduced.

## Observed outcome and completion verification

The completed 1,000-update pilot processes 64,000 reconstruction examples (32,000 encoded states and 32,000 predicted windows), not an exhaustive pass over every reconstruction pair. Its one seed and full-training-corpus diagnostics do not measure held-out performance.

Correct embeddings yield 12.50% exact reconstruction for current states and 17.58%, 13.67%, and 11.72% for predictions at horizons 1–3. Shuffled embeddings yield 0.39%, 1.17%, 0.39%, and 0.39%, respectively; constant embeddings yield zero exact matches. The substantial shuffle degradation supports state-dependent decoding. Future predictions also beat persistence on matched targets: persistence gives 3.13%, 1.17%, and 1.56% exact match. The model therefore extracts useful predictive information through one soft token, while full observation reconstruction remains unreliable.

Horizon 3 prediction trails its matched encoded-target reference (11.72% versus 16.41% exact match). Horizons use independently sampled panels, so their absolute scores are not a controlled measure of horizon degradation. The adapter was supervised on predictions and may compensate for systematic WM errors.

Correct-prefix generations hit the 387-token output limit on 10.16% of current examples and 8.20%, 6.25%, and 5.08% of future examples. Constant-prefix generations all hit this limit. Teacher-forced loss and word overlap therefore need the exact-match and termination diagnostics retained in the CSV; the pilot does not establish reliable factual reconstruction.

Training and evaluation completed across checkpoint-resumed interactive allocations, each at most one hour. Evaluation originally repeated deterministic identical-input decoding. Exact generation equality was verified for all 768 existing shuffled outputs and 512 constant outputs before caching was introduced; the remaining horizon-3 shuffled and constant generations reuse saved outputs and are rescored against their own targets. Teacher-forced losses are recomputed for every panel. Raw records and evaluation-source revisions are retained in the original run.

All 1,000 optimizer rows, 58 evaluation rows, and 6,656 generated examples were independently checked against saved targets and metrics; checkpoint step, normalization, and shuffled-generation equivalence were verified. The rendered figure was visually inspected. [Independent verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot/independent_verification.json).
