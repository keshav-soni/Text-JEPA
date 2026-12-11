# ScienceWorld phase-change decoder data

Each row pairs a fixed question with one or two frozen ModernBERT state vectors and an answer derived from an expert trajectory. The six tasks, official variation splits and trajectory hashes are recorded in the [collection manifest](../../scienceworld_phase/collection.json). All replays of a variation stay in the same split.

| Examples | Train | Dev | Test |
|---|---:|---:|---:|
| Expert episodes | 1,056 | 85 | 94 |
| Reconstruct the observation | 40,920 | 4,508 | 4,640 |
| Name the current room | 40,920 | 4,508 | 4,640 |
| List the carried items besides the orange | 40,920 | 4,508 | 4,640 |
| Give the explicit thermometer reading in °C | 10,881 | 1,558 | 1,231 |
| Recover the preceding command | 39,864 | 4,423 | 4,546 |

For example, training trajectory `measure-melting-point-unknown-substance/92/replay-0` at timestep 14 yields all five questions.

| Question | Reference answer |
|---|---|
| Reconstruct the environment observation represented by this state. Output only the observation text. | the thermometer measures a temperature of 16 degrees celsius |
| What room is the agent in? Output only the room name. | kitchen |
| Which items is the agent carrying besides its starting orange? List the item names in alphabetical order, separated by commas, or answer none. | thermometer |
| What temperature did the thermometer just measure? Output only the number in degrees Celsius. | 16 |
| Which single ScienceWorld command immediately preceded the final state shown? Output only the command. | use thermometer in inventory on solid unknown substance g |

Temperature questions require a fresh measurement in the endpoint observation. In the example, the carried thermometer's inventory description says 10 °C while the measurement returned 16 °C. Inventory answers name directly carried items, strip container contents and thermometer readings, and use `none` when only the starting orange remains.

`frames.jsonl.gz` records the episode, timestep, goal, observation, and outgoing action. The reconstruction, state, and inverse files contain the prompt, reference answer, and ordered vector references. For inverse actions these reference adjacent states from the same episode. Histories include previous observations and commands through the given state. Consequently, the encoded successor can retain a trace of the command being recovered.

The three-action test panel adds matched observed-endpoint, unchanged-start and forecast inputs to each eligible question. The full evaluation also builds the analogous panels for horizons 0 through 10. The training sampler only reads observed training inputs. The [manifest](manifest.json) contains per-split counts and file digests. The local [state vectors](../../../runs/scienceworld_phase/decoder_bundle/views/) use the same row indices.
