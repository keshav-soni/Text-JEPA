# ALFWorld decoder transfer tasks

The starting point is the projection trained to reconstruct the current observation. Each input state is the 768-dimensional mean of the non-padding ModernBERT tokens for the ordinary Text-JEPA history, including the goal, prior observations and commands, and the current observation. Each vector becomes one soft token for frozen Qwen3-4B. The new task instruction is supplied to Qwen as text. The reconstruction checkpoint can be evaluated directly on these prompts. [Reconstruction baseline and mixed-decoder comparison](../../results/alfworld/text-jepa/decoder_tasks/original_projector/current_state/README.md)

## Task definitions

| Task ID | Input at inference | Expected output and scoring |
|---|---|---|
| `agent_location` | Current state | Name one numbered receptacle sharing the agent's simulator position, or `none`. Any co-located receptacle is accepted. |
| `holding` | Current state | Exact held object instance, such as `potato 2`, or `none`. Report empty-handed and holding examples separately. |
| `previous_valid` | Current state after an attempted action | Was the immediately preceding command admissible before execution? Score yes/no accuracy and balanced accuracy. Initial frames have no preceding action. |
| `object_location` | Current state and a question naming an object instance | Give its direct container/support or `inventory`. Choose one deterministic query per eligible frame from locations established in feedback so far and confirmed by current simulator facts. Report current-observation evidence and earlier evidence separately. |
| `inverse` | Two projected states in temporal order | Recover the exact attempted command between the states. Report command match, verb match, macro command match by verb, and valid/invalid subsets. Both states have the usual Text-JEPA encoding. The second includes the command and its resulting observation, so success can reflect retrieval of the action from history. |
| `next_action` | Goal text and current state | Output one environment command. Report demonstrated-next-command match and simulator admissibility. An admissible action can still make no progress toward the goal. |
| `plan` | Goal text and current state | Output a sequence of environment commands, one per line. Primary metric is whether executing the proposed sequence from that exact state wins the game. Also report executability and reference-sequence match. |

Planning references are the remaining valid commands of one replay-verified successful demonstration. The recorded path can contain exploration and alternative solutions can succeed. Invalid no-ops are skipped in the reference continuation. The evaluator restores the original trajectory prefix, including any invalid attempts, before trying the model's commands. It stops at the first invalid command, game completion or end of output. This is **open-loop** planning: the model sees one state and receives no new observations while writing its plan. Terminal frames are excluded from planning. Exact answer scoring lowercases, normalizes whitespace and ignores trailing periods. Instance numbers matter.

## Files and splits

The compressed JSONL files under [alfworld](alfworld) contain a row per prompt. `state_{train,dev,test}` contains four QA tasks, `inverse_{train,dev,test}` contains attempted transitions, and `planning_{dev,test}` contains the two planning tasks. Training rows for QA and inverse dynamics are available for a later supervised run. The initial transfer evaluation uses the unchanged reconstruction projection. Planning is evaluation-only.

| Task | Train | Dev | Test |
|---|---:|---:|---:|
| Agent location | 52,773 | 6,006 | 1,092 |
| Held object | 52,773 | 6,006 | 1,092 |
| Previous command validity | 47,761 | 5,451 | 952 |
| Object location | 44,273 | 5,004 | 909 |
| Inverse dynamics | 47,761 | 5,451 | 952 |
| Goal-conditioned next action | — | 5,451 | 952 |
| Goal-conditioned plan | — | 5,451 | 952 |

On test, 812 attempted commands were admissible and 140 failed. An always-yes validity answer scores 85.3% accuracy and 50% balanced accuracy. Of the 909 object-location questions, 609 use evidence from an earlier frame. Eighty frames allow multiple correct agent-location answers. For single-target supervised QA, the first entry in the sorted location answer list is a reproducible target, and evaluation accepts any listed answer.

- **Train and dev** inherit the reconstruction experiment's game-disjoint partition of the expanded ALFWorld training corpus. Dev was previously used to monitor reconstruction. These trajectories contain naturally occurring failed commands.
- **Test** uses all 140 games in the official `valid_seen` manifest, whose game IDs are disjoint from the reconstruction and task-fitting pools. These are seen-environment games. Each test trajectory follows the provided walkthrough with one deterministic additional inadmissible command, issued in the simulator and verified to leave the facts unchanged. This gives the validity question both labels. The frequency of failed attempts in this split is a design choice. Official `valid_unseen` remains available for an evaluation in unseen environments.
- `frames.jsonl.gz` indexes the states. Each task row has an ID, game, trajectory, timestep, task type, prompt, ordered input references and reference answers. Inverse rows are indexed by the **successor** timestep. Their input rows are the predecessor and successor from the same episode. `answers`, eligibility flags, evidence timestamps, simulator metadata, and frame text are evaluator data. Only the task prompt and referenced projected vectors go into Qwen.
- `manifest.json` contains counts and SHA-256 hashes. Input vectors live in the local [current-state matrix](../../runs/decoder_tasks/views/current.npy). Index it with `inputs[i].row`. The train/dev rows reuse the same cached vectors used for reconstruction. Test states use the same pinned backbone and history builder.

## Running the evaluation

From the repository root, after sourcing `env-train.sh`, prepare the examples and materialize the vectors using the two commands below. The prepared data and vectors can be used directly on this machine.

```bash
python scripts/prepare_decoder_tasks.py
python scripts/encode_decoder_task_states.py
```

For example, evaluate inverse dynamics with the reconstruction-only checkpoint on 32 development transitions. Omit `--limit` for the full split or `--task` to evaluate all tasks. Each input state goes through the same projection independently. Generation uses greedy decoding with thinking disabled. The token budget is configurable with `--max-new-tokens`; check the saved `terminated` flag when interpreting long plans.

```bash
python scripts/infer_decoder_tasks.py --split dev --task inverse --limit 32 \
    --out runs/decoder_tasks/inverse_dev32.jsonl
python scripts/score_decoder_tasks.py --split dev \
    --predictions runs/decoder_tasks/inverse_dev32.jsonl \
    --out runs/decoder_tasks/inverse_dev32_scores.json
```

For task-specific projection training, fit on the QA and/or inverse train files, tune prompts and checkpoints on dev, and compare the frozen reconstruction baseline with those checkpoints on the same test IDs. Report each task separately. A later supervised planning study would need its own train-only demonstrations and should retain simulator goal success as its principal measure.

## Verification

All inverse references matched the recorded command between adjacent rows of the same trajectory. The 58,779 train/dev vectors matched the original reconstruction vectors bit for bit. Reference answers on a six-example-per-task panel in each of dev and test passed the scorers, including simulator goal success for the reference plans.

The reconstruction-only checkpoint also completed a 28-example development smoke test, four per task. It matched three of four validity answers and had zero strict reference matches on the other six tasks. None of its four plans won. Some short-answer responses contained prose, which the label-only scorer rejects. This sample checks the inference path and answer format. A model comparison requires a larger panel. [Development outputs](../../runs/decoder_tasks/dev_smoke.jsonl) · [Scores and denominators](../../runs/decoder_tasks/dev_smoke_scores.json)

[3,000-update mixed decoder results and baseline comparisons](../../results/alfworld/text-jepa/decoder_tasks/original_projector/current_state/README.md)
