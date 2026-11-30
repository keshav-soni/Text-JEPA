# Decoder tasks with the 3,000-update mixed projection

The 3,000-update mixed projection reconstructed 96 of 256 observations exactly, up from 49 for the shorter mixed run and 83 for the reconstruction-only run. On inverse dynamics it recovered 532 of 952 complete commands, up from 360 and zero, respectively.

[Explore six complete test trajectories with step-by-step predictions](trajectory_examples.md).

[Compare directly encoded states with one- to ten-step dynamics forecasts on held-out games](heldout_rollouts/README.md).

The [validation rollout figure](validation_rollouts/scores_by_horizon_three_tasks.png) shows observation word F1, object location and inverse action on the same 555 development trajectories from 351 games used for the linear probes. The [per-horizon metrics](validation_rollouts/metrics.csv) give each task's eligible window and game counts.

| Evaluation | Examples | Reconstruction only | Mixed, 1k | Mixed, 3k |
|---|---:|---:|---:|---:|
| Observation reconstruction, exact match | 256 | 32.4% | 19.1% | 37.5% |
| Observation reconstruction, word F1 | 256 | 0.822 | 0.638 | 0.824 |
| Agent location, exact match | 1,092 | 0.6% | 63.4% | 75.6% |
| Held object, exact match | 1,092 | 3.8% | 56.6% | 72.3% |
| Object location, exact match | 909 | 0.0% | 45.0% | 60.4% |
| Previous command valid, accuracy | 952 | 83.3% | 87.4% | 89.6% |
| Previous command valid, balanced accuracy | 952 | 72.2% | 57.1% | 66.1% |
| Inverse action, exact command | 952 | 0.0% | 37.8% | 55.9% |
| Inverse action, correct verb | 952 | 2.2% | 80.8% | 85.2% |

**Reconstruction.** Against the shorter mixed run, exact match improved by 18.4 percentage points (paired 95% interval +13.3 to +23.6). Against reconstruction-only, it improved by 5.1 points (+1.2 to +9.0), with similar overall word F1. All three runs had zero exact matches on the 53 observations with target wording absent from the training pool. On these 53, word F1 was 0.645 for reconstruction-only, 0.457 for mixed 1k and 0.578 for mixed 3k.

On the same 256 observations, the reconstruction-only baseline gave 83 exact matches with the correct state token, one with shuffled tokens, and zero with a constant training-mean token.

**State and action details.** On frames with an object actually in hand, the longer run named it correctly 47.2% of the time, up from 17.7% for mixed 1k. It located an object from earlier evidence on 55.0% of examples, up from 38.1%. For validity, the longer run identified 807 of 812 valid and 46 of 140 invalid commands. Across training, 340 of its 15,891 sampled validity answers were “no”. Inverse exact match improved by 18.1 points (+15.4 to +20.8). All 532 exact commands were admissible.

## Exposure and comparison design

| Run | Updates | Reconstruction draws | Distinct reconstruction frames | QA draws | Inverse draws |
|---|---:|---:|---:|---:|---:|
| Reconstruction only | 1,000 | 64,000 | 37,136 | 0 | 0 |
| Mixed, 1k | 1,000 | 21,334 | 17,493 | 21,333 | 21,333 |
| Mixed, 3k | 3,000 | 64,000 | 52,773 | 64,000 | 64,000 |

The new projection was trained from fresh seed-42 initialization with frozen ModernBERT and Qwen3-4B. Batch size 64, optimizer, 100-update warmup, peak learning rate 0.001 and final rate 0.00001 matched mixed 1k. The cosine decay spanned the longer run. Reconstruction drew shuffled epochs, covering every training frame once followed by another 11,227 draws. QA types had equal sampling probability, and QA examples and inverse transitions were sampled with replacement. The sampling streams were replayed and checked against the RNG states saved in the final checkpoints. Both training duration and reconstruction coverage changed, so the comparison measures their combined effect.

The final checkpoint was prespecified. Reconstruction scores use the same 256-example development panel from 169 games. QA and inverse scores use all 4,997 prepared test prompts across 140 official valid_seen games, with identical prompts, states and greedy generation settings across runs. Each inverse prompt receives the two standard consecutive state tokens, including the command in the successor history. Intervals use 2,000 paired bootstrap draws of whole games for one training seed.

[Trained projection](../../../../runs/modernbert_mixed_decoder_3k/projection.pt) · [Paired differences from mixed 1k](comparison_to_short_mixed.csv) · [Paired differences from reconstruction-only](comparison.csv) · [Sampling audit](exposure_audit.json) · [Training settings and development losses](training_summary.json) · [Test scores](test_scores.json) · [Test generations](test_predictions.jsonl) · [Reconstruction generations](reconstruction_dev.json)
