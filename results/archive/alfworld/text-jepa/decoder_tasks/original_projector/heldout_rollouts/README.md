# Decoding held-out ModernBERT dynamics rollouts

Figure 2 now uses the [projector trained on command-masked inverse pairs](../../masked_inverse_training/README.md). The [earlier masking experiment](../inverse_masked_at_eval/README.md) applied the mask at evaluation only. The original action-conditioned scores are recorded below.

The frozen 3,000-update mixed decoder reads states in the 768-dimensional frozen ModernBERT mean space. The action head and residual predictor come from the batch-64, 6,000-update world model trained with three-step rollouts. All results use the 140 official ALFWorld valid_seen games in the decoder test set.

At three steps the rollout yields almost the same agent-location and object-location accuracy as encoding the actual endpoint. On the 627 windows where the agent's location changed, the rollout gets 67.0% right, the encoded endpoint 67.8%, and the unchanged start 4.5%. Failed actions account for much of the gap in reconstruction. On 592 valid endpoints, exact reconstruction is 35.6% from the rollout and 38.3% from the observed endpoint. On the 80 invalid endpoints those scores are 0.0% and 53.8%. The rollout also labels zero of the 80 failed actions as invalid.

![Decoder performance by forecast horizon](scores_by_horizon.png)

## At the three-step training horizon

Scores are on a 0–100 scale. The last column gives the paired dynamics advantage over the unchanged start in percentage points, with a 95% interval from resampling whole games.

| Measure | Examples | Encoded endpoint | Dynamics rollout | Unchanged start | Rollout gain (95% interval) |
|---|---:|---:|---:|---:|---:|
| Observation, exact match | 672 | 40.2 | 31.4 | 0.3 | +31.1 (+26.8 to +35.5) |
| Observation, word F1 | 672 | 76.3 | 67.0 | 21.9 | +45.1 (+42.3 to +47.9) |
| Agent location | 672 | 68.3 | 68.2 | 9.7 | +58.5 (+54.1 to +63.2) |
| Held object | 672 | 60.0 | 57.4 | 21.9 | +35.6 (+31.1 to +40.2) |
| Object location | 672 | 55.8 | 55.2 | 36.0 | +19.2 (+15.1 to +23.3) |
| Command validity, accuracy | 672 | 90.9 | 87.4 | 83.6 | +3.7 (+2.2 to +5.2) |
| Command validity, balanced accuracy | 672 | 64.6 | 49.6 | 47.5 | +2.1 (+1.3 to +2.9) |
| Invalid commands detected | 80 | 30.0 | 0.0 | 0.0 | +0.0 (+0.0 to +0.0) |
| Inverse action, exact command | 672 | 55.2 | 58.3 | 1.8 | +56.5 (+51.9 to +60.9) |
| Inverse action, verb | 672 | 87.5 | 96.7 | 18.8 | +78.0 (+75.5 to +80.4) |

## Forecast performance by horizon

Each cell shows the dynamics rollout. The CSV also gives both matched controls for each horizon and metric. Object-location questions require a grounded object at the endpoint. Validity and inverse actions require a preceding command.

| Steps | Windows | Games | Recon. exact | Recon. word F1 | Agent location | Holding | Object location | Validity balanced | Inverse exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1092 | 140 | 33.2 | 76.7 | 75.6 | 72.3 | 60.4 | 66.1 | 55.9 |
| 1 | 952 | 140 | 26.2 | 62.9 | 68.6 | 68.7 | 61.9 | 48.7 | 57.5 |
| 2 | 812 | 140 | 30.4 | 66.0 | 69.3 | 61.3 | 58.5 | 49.5 | 54.8 |
| 3 | 672 | 140 | 31.4 | 67.0 | 68.2 | 57.4 | 55.2 | 49.6 | 58.3 |
| 4 | 532 | 140 | 28.0 | 65.1 | 66.5 | 60.0 | 51.5 | 50.0 | 55.5 |
| 5 | 392 | 134 | 29.8 | 67.9 | 66.3 | 65.1 | 52.3 | 50.0 | 52.6 |
| 6 | 258 | 94 | 20.5 | 63.8 | 64.0 | 62.0 | 48.4 | 50.0 | 55.0 |
| 7 | 164 | 87 | 23.8 | 72.8 | 67.7 | 66.5 | 50.0 | 50.0 | 54.3 |
| 8 | 77 | 49 | 27.3 | 73.1 | 70.1 | 70.1 | 42.9 | 50.0 | 58.4 |
| 9 | 28 | 23 | 28.6 | 79.9 | 82.1 | 82.1 | 57.1 | — | 60.7 |
| 10 | 5 | 5 | 20.0 | 86.7 | 100.0 | 100.0 | 40.0 | — | 40.0 |

## One endpoint, three ways to reach it

In the [book trajectory](../current_state/trajectory_examples.md), the three-step forecast starts just after the agent picks up book 2 from bed 1. The recorded commands are `go to sidetable 1`, `open drawer 2`, `move book 2 to sidetable 1`. Opening the drawer fails. The decoder is scored after the final placement.

| Endpoint target | Simulator | Encoded endpoint | Three-step rollout | Unchanged start |
|---|---|---|---|---|
| Observation | You move the book 2 to the sidetable 1. | You move the book 2 to the sidetable 1. | You move the book 2 to the sidetable 1. | You pick up the book 2 from the bed 1. |
| Agent location | sidetable 1 | sidetable 1 | sidetable 1 | bed 1 |
| Holding | none | none | none | book 2 |
| Where is cellphone 2? | bed 1 | sidetable 1 | sidetable 1 | bed 1 |
| Final command valid? | yes | yes | yes | yes |
| Final command | move book 2 to sidetable 1 | move book 2 to sidetable 1 | move book 2 to sidetable 1 | take book 2 from bed 1 |

## What each decoder sees

- **Encoded endpoint.** Encode the observed history through the target frame, including its actual observation. This is the direct readout reference for the very same target and prompt.
- **Dynamics rollout.** Encode only the starting history. Apply the learned transition once per recorded command, including invalid attempts. The rollout receives no subsequent feedback, validity labels or states. Decode the resulting latent with the original frozen projection and Qwen3-4B.
- **Unchanged start.** Decode the starting latent against the same endpoint targets without applying any transitions.
- **Inverse dynamics.** Decode the last two observed states for the encoded reference, the last two states on the forecast path for the rollout, and two copies of the starting state for persistence. At one step the first rollout state is the observed start. At step zero, inverse uses the recorded neighboring pair in all three conditions where a predecessor exists. The action is an input to the dynamics, so recovering that action measures whether its identity survives in the latent pair. It does not evaluate action selection.
- **State questions.** Questions and answer keys come from the endpoint. The object-location prompt supplies the name and instance number of the queried object. The validity question concerns the final command in the window.
- **Sampling.** Each eligible start contributes exactly once per horizon. Later horizons select progressively longer episodes. At ten steps only five games qualify and all five final commands were valid, so balanced validity is undefined. Compare methods within the same horizon.

Observation exact match uses the raw text. Word F1 uses whitespace-token overlap. State answers and commands use the existing normalized exact-match scorer. Balanced validity averages recall on valid and invalid commands. Confidence intervals use 2,000 paired bootstrap draws of whole games, with one frozen model pair. Reconstruction uses greedy generation capped at 387 tokens, and short answers use the existing 192-token cap. Identical prompt and latent inputs share a generation. Directly encoded QA and inverse answers use the original verified test generations.

The zero-step QA and inverse metrics reproduce the saved test scores. We also checked the 46 states in the earlier qualitative walkthroughs, which used smaller decoding batches. The new reconstruction text was identical on 38 states. All eight differing outputs missed the exact target in both runs, so the exact-match judgments agreed on all 46.

[All metrics, sample counts and paired intervals](metrics.csv) · [Per-window answers and generations (gzip)](predictions.jsonl.gz) · [Checkpoint and data provenance](provenance.json) · [Mixed decoder results](../current_state/README.md)

To reproduce from the repository root with the training environment active, run

```bash
python scripts/evaluate_decoder_rollouts.py
python scripts/score_decoder_rollouts.py
```
