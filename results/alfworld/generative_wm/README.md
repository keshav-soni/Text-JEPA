# History-only generative ALFWorld baseline

Qwen3-4B predicts the next observation from the public goal, initial observation, preceding observations and executed commands, and the attempted command. The frozen and fine-tuned conditions use the same pinned Qwen3-4B snapshot as the existing decoder. During an open-loop forecast the recorded actions remain fixed and the model consumes its own generated observations. Horizon 1 is a next-observation prediction.

The base system instruction is “You are the ALFWorld environment. Given the interaction so far and the attempted command, return only the next environment observation.” The three-shot prompt appends public training transcripts and marks the start of a separate episode. The model receives the logged goal and initial observation on the first user turn and the executed action on each user turn. Rewards, validity flags, admissible actions, simulator facts, source actions and game identifiers are excluded from the inputs.

## Protocol

- The 5,012 training trajectories from 3,202 games supply SFT examples and ICL demonstrations. The development partition contains 555 trajectories from 351 different games. The 140 official valid_seen games form a separate test partition. [Split manifest](../../../data/decoder_tasks/alfworld/manifest.json)
- The initial paired pilot selects one game from each of the six development task types, then one trajectory per game (seed 42). Every eligible start is evaluated. The three-shot arms independently sample three distinct training games and one complete demonstration per game, with seeds 42, 7, and 123. In the zero-shot and SFT conditions, the target episode follows the system instruction directly. Decoding is greedy with thinking disabled and up to 387 output tokens per observation.
- The action-only control returns the most frequent training response for the exact executed command, with the global mode for unseen commands. Ties follow first occurrence in the prepared training frames. The [full development scores](lookup_dev/metrics.csv) include exact match and whitespace word F1 by horizon, command validity, and verb.
- SFT uses causal cross-entropy over the observation tokens and EOS of every assistant turn. The Qwen non-thinking prefix is supplied explicitly at each turn. The 4B model uses full-weight AdamW, FP32 master weights and optimizer moments, BF16 autocast, gradient checkpointing, global batch 128, a constant learning rate of 1e-5 after ten warmup updates, and five epochs. An epoch contains 40 optimizer updates, 3,284,479 input tokens and 1,169,361 supervised tokens. The last batch contains the remaining 20 trajectories. Each epoch ends with an atomic checkpoint and a fixed 12-trajectory development loss diagnostic. Epoch five is the primary checkpoint.
- State questions reuse the existing ALFWorld queries and answer keys. The **shared** readout re-encodes the forecast transcript with the frozen ModernBERT mean and applies the existing mixed projection and frozen Qwen. Inverse recovery with that readout includes the executed command in the successor history, as in the original experiment. The **native** readout uses a separate frozen copy of Qwen3-4B as a text reader. For inverse inference it receives the history before the final command and only the resulting observation. Feedback can still echo parts of the command. The **native_gold** control uses the true history and observation. Its indices refer to actual endpoint frames.
- The scorer joins the published latent decoder predictions by trajectory, start, endpoint, and task. Metrics are fractions. Differences and percentile intervals use the same fraction scale, with 2,000 paired resamples of games for all-window comparisons. The masked inverse question has its own input contract and no paired latent delta. Use the sample and game counts when interpreting small pilot results.

## Reproduction

Run from the repository root with the existing local model snapshots and ALFWorld artifacts. Set the output directory to a fresh path when changing the model, demonstration draw, or panel. Completed horizons can be reused after interruption.

```bash
source env-train.sh
export PYTHONPATH=.:scripts
run=runs/generative_alfworld

python -m pytest -q tests/test_generative_alfworld.py
python scripts/run_generative_alfworld.py --lookup --out "$run/lookup_dev"
python scripts/run_generative_alfworld.py --games-per-type 1 --batch-size 24 --out "$run/pilot_zero"
python scripts/run_generative_alfworld.py --games-per-type 1 --batch-size 24 --shots 3 --demo-seed 42 --out "$run/pilot_three42"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train_generative_alfworld.py --out "$run/sft"
python scripts/run_generative_alfworld.py --model "$run/sft/epoch_5" --games-per-type 1 --batch-size 24 --out "$run/pilot_sft"
python scripts/read_generative_alfworld.py --run "$run/pilot_sft" --reader shared
python scripts/read_generative_alfworld.py --run "$run/pilot_sft" --reader native
python scripts/read_generative_alfworld.py --run "$run/pilot_sft" --reader native_gold
python scripts/score_generative_alfworld.py --run "$run/pilot_sft"
```

Omit `--games-per-type 1` for all eligible trajectories. Use `--split test` with a separate output path for valid_seen. Native-gold answers can be joined to each forecast on trajectory, endpoint, and task.

## Interpretation

The training schedule follows Table 7 of Li et al. Our trainer uses the existing Text-JEPA CUDA environment and the original Qwen checkpoint. Stage 1 predicts public feedback from logged actions. A closed-loop agent acting inside a generated game would answer a different research question. The recorded policy can choose commands in response to details of the real game that the model has never observed. [Paper and appendix](https://aclanthology.org/2026.acl-long.366.pdf) · [Authors' implementation](https://github.com/X1AOX1A/Word2World)

Object-location questions are selected from the original endpoint labels for both models. The query names an object that may first have appeared during the forecast. The CSV separates evidence available at the starting frame from evidence first recorded later. Action validity is imbalanced on these trajectories. Use balanced accuracy and invalid-command recall alongside aggregate exact match. The number and composition of eligible trajectories also change with horizon.

The direct observation score compares text returned by each generative WM to the recorded observation. Text-JEPA's corresponding score includes errors from its latent-to-text decoder. The shared state QA scores also include the effects of encoding and reading a generated transcript. The native reader's real-history score controls for its own reading and answer-format errors. Its masked inverse metric measures recovery of the recorded command, which can be ambiguous even with true feedback.

## Full validation action lookup

At three steps, 4,341 forecast windows from 351 games are eligible. Grouping by the **exact final executed command** shows where memorizing feedback works. Each model is scored against the same recorded endpoint. The unseen-command lookup returns the global training mode.

| Training examples of the command | Windows | Games | Action lookup word F1 | Text-JEPA + decoder word F1 |
|---|---:|---:|---:|---:|
| All windows | 4,341 | 351 | 84.5% | 74.6% |
| One distinct feedback string | 1,141 | 328 | 98.8% | 88.8% |
| Multiple distinct feedback strings | 3,068 | 350 | 82.2% | 69.4% |
| Command absent from training | 132 | 83 | 15.2% | 71.1% |

A single game may contribute windows to several rows. Invalid final commands account for 98 of the 4,341 windows. Both methods score 6.1% word F1 on those windows. [Per-window predictions](lookup_dev/predictions.jsonl.gz) · [All scores and counts](lookup_dev/metrics.csv)

## Paired validation pilot

Six held-out games contribute 40 windows at one step, 28 at three steps and two at ten steps. In the table, observation word F1 is scored directly. Object location and inverse action use the common frozen ModernBERT + Qwen readout, with exact-match scoring. Seed 42 is the primary demonstration draw. Seeds 7 and 123 both produced 86.5% three-step observation word F1.

| Method at three steps | Observation word F1 | Object location | Inverse action |
|---|---:|---:|---:|
| Frozen Qwen, zero shots | 57.8% | 39.3% | 46.4% |
| Frozen Qwen, three shots | 85.3% | 42.9% | 78.6% |
| Qwen SFT, epoch one | 86.3% | 46.4% | 64.3% |
| Action lookup | 91.6% | 42.9% | 78.6% |
| Text-JEPA + decoder | 80.0% | 57.1% | 85.7% |

After the first SFT epoch, exact observation match is 21/28 (75.0%), compared with 12/28 (42.9%) for the primary three-shot run. Validation token cross-entropy on the fixed loss panel falls from 1.557 to 0.202 nats. The primary SFT comparison uses epoch five. [First-checkpoint horizon figure](pilot_epoch1_horizons.png) · [Matched three-step comparison](pilot_epoch1_three_steps.csv) · [Training loss](training.csv)

On the same 28 three-step windows, epoch-one SFT gives the correct agent location on 20/28 and the correct held object on 18/28. Text-JEPA gives 24/28 and 18/28. For SFT, holding accuracy is 9/10 when empty-handed and 9/18 when a numbered object must be named. Only two pilot windows reach horizon ten. [Agent location and held object across horizons](pilot_epoch1_agent_state_horizons.png) · [Three-step scores](pilot_epoch1_agent_state_three_steps.csv)

With the final command masked, the frozen text reader recovers 16 of 28 commands from three-shot forecasts and 13 of 28 from the corresponding true histories. Multiple commands can yield the same feedback. A generated observation that echoes an action can make the inverse task easier. [Horizon figure](pilot_horizons.png) · [Three-shot predictions](pilot_three42/predictions.jsonl.gz) · [Matched scores](pilot_three42/metrics.csv)

After training, `bash scripts/evaluate_generative_alfworld.sh` runs the paired pilot and full validation suite. It scores the action lookup, zero-shot, primary three-shot and epoch-five SFT conditions at horizons 1–10. The alternative demonstration draws cover the pilot. Each full-validation arm has 31,899 eligible forecast windows. The script saves model outputs and stage logs under `runs/generative_alfworld` and exports matched predictions, scores and horizon plots here. The full suite uses the development partition throughout. [Evaluation entry point](../../../scripts/evaluate_generative_alfworld.sh)

## Decisions for review

- **Inverse dynamics.** Use the common reader for continuity with the latent-WM evaluation and the masked-command reader for action recovery. Which should headline the comparison? The common reader's successor history includes the command. The masked reader can recover commands from cues in the predicted observation and can miss commands that have indistinguishable feedback.
- **Generalization.** Should an action-balanced challenge set be the next experiment? Three-step all-window F1 favors action lookup, and the comparison reverses on commands absent from training. A separate challenge set could increase coverage of that slice and of invalid commands while preserving the original validation benchmark.
- **Model size.** Qwen3-4B controls for the existing decoder backbone. The 8B run is a separate scaling experiment. On this GPU, scaling full-weight AdamW with FP32 weights and optimizer moments would require a memory change, such as optimizer offload.

[Matched rollout latency, training cost and model size](efficiency/README.md)
