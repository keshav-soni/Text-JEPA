# Portable training inputs

The active dataset is `trajectories/alfworld_train.jsonl`. All trajectories of a
game share one partition, stratified by task type. The portable trainer and probe
suite use a common seed-42 split. Other exports below provide source provenance
and historical labels.

The [decoder transfer tasks](decoder_tasks/README.md) provide state questions, adjacent-state action recovery, and goal-conditioned planning examples for the frozen ModernBERT projection.

## ScienceWorld trajectories

The [six-task phase-change dataset](scienceworld_phase/collection.json) contains fresh expert replays, room and inventory labels, and an audit of official variation splits. Its 37,752 training windows match the scale of the ALFWorld frozen-mean run. [Collection and training instructions](../results/scienceworld/text-jepa/phase_change/README.md)

The [phase-change decoder examples](decoder_tasks/scienceworld_phase/README.md) cover observation reconstruction, room, carried items, explicit temperatures, and inverse actions.

The older [27-task family dataset](scienceworld/) contains the trajectories and state labels for the family probes. The example below describes the original three-task pilot. ScienceWorld can generate different gold
paths on repeated runs of the same variation. Use the checked-in files to
repeat an experiment on the same episodes.

Install the pinned dependencies with `python -m pip install -r requirements-scienceworld.txt`
using Python 3.9 or newer and make sure Java is on your path. This run used
Java 21. From the repository root, run:

```bash
python scripts/prepare_scienceworld.py --out runs/scienceworld_dataset \
    --tasks find-living-thing find-non-living-thing boil \
    --limit-per-split 20 8 9
```

The pilot used seed 42 to sample up to 20 train, 8 dev, and 9 test variations
per task from the official splits, without simulator simplifications. Use a new
output directory for each run. The simulator generates the gold path, then
resets and replays it. The original pilot retained completed episodes with score 100. The current version of this collector also accepts incomplete and partial-score paths with at least three transitions by default.

Each split's JSONL file stores the observation before each action, with a final
observation and a null action. The matching `*_labels.jsonl` file stores room
and raw inventory by trajectory ID and timestep. `report.json` records replay
failures and counts three-step windows where the room, inventory descriptions,
or number of reported inventory entries changes. Inventory descriptions can change
when an item changes state, such as a thermometer's reading.

### Train the ScienceWorld baseline

Get the same ModernBERT-base snapshot used for the ALFWorld frozen-mean run.
The preparation script checks the weights and tokenizer against the recorded
hashes. From the training environment, run:

```bash
export TEXT_JEPA_BACKBONE="$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('answerdotai/ModernBERT-base', revision='8949b909ec900327062f0ebf497f51aef5e6f0c8', allow_patterns=['*.json', 'model.safetensors']))")"
python scripts/prepare_portable_training.py scienceworld --smoke --run-dir runs/scienceworld_smoke
python -u runs/scienceworld_smoke/source/scripts/train_updates.py \
    --run-dir runs/scienceworld_smoke --device cpu
```

The CPU check uses four updates at batch size 2 and caps inputs at 512 tokens.
For the full baseline, prepare a new run without `--smoke` and run the printed
training command on a CUDA GPU. The full configuration uses native ModernBERT
context, three-step prediction, batch size 64, 6,000 updates, and a peak
learning rate of 0.001 with 600 warmup updates. It predicts the frozen
768-dimensional token mean with prediction loss alone. The action head and
predictor start from fresh seed-42 initialization.

Training uses only `train.jsonl`, and the loss diagnostics use windows from
that file. `split.json` keeps dev and test IDs for later evaluation.

## How the corpus was built

Agent-G2 supplied 3,553 successful trajectories from 3,553 official ALFWorld training games. A source audit identified 2,156 additional AgentTraj-L candidates with verified training-game IDs. AgentInstruct records lacked full game IDs and were excluded. [Source audit](../results/archive/alfworld/text-jepa/public_trajectory_source_audit/audit.json)

Replaying the original commands added 230 trajectories. Translating `put OBJECT in/on RECEPTACLE` to `move OBJECT to RECEPTACLE` and replaying those commands added another 1,784. The expanded corpus covers the same 3,553 games with **5,567 successful trajectories, 53,212 transitions and 42,078 overlapping three-step windows**. [Unchanged-command replay](provenance/agenttraj_l_unchanged/replay_report.json) · [Translation ledger](provenance/agenttraj_l_translated/translation_ledger.csv) · [Final corpus counts](provenance/agenttraj_l_translated/merge_report.json)

## Included data

| Path | Purpose |
| --- | --- |
| `trajectories/alfworld_train.jsonl` | Active expanded corpus: 5,567 trajectories and 42,078 K=3 windows. |
| `trajectories/alfworld_agentg2_train.jsonl` | Original corpus: 3,553 trajectories and 18,042 K=3 windows. Source component of the active corpus. |
| `trajectories/alfworld_agenttraj_l_train.jsonl` | All added AgentTraj-L trajectories, including explicitly translated placement commands. |
| `trajectories/alfworld_agenttraj_l_unchanged_train.jsonl` | Added trajectories whose original commands replay unchanged. |
| `trajectories/alfworld_agenttraj_l_translated_train.jsonl` | Added trajectories with the documented placement-command translation. |
| `probes/holding_receptacle/labelled_trajectories.jsonl.gz` | Oracle labels from verified ALFWorld replay of the original corpus. Historical lossless gzip export. |
| `probes/holding_receptacle/split.json` | Original seed-42, task-ID-disjoint probe fitting/evaluation assignment. |
| `probes/holding_receptacle/labels_summary.json` | Label policy, source hashes, and counts. |
| `probes/holding_receptacle/examples.jsonl.gz` | Original example ordering, labels, and tokenized-input hashes; no embeddings. |
| `manifests/alfworld/` | Original official game manifests, with relative game paths and unchanged hashes. |
| `provenance/` | Source revisions, admission/replay audits, and translation ledger. Original paths here are historical provenance, not runtime dependencies. |
| `training_inputs.json` | SHA-256 hashes, sizes, and original locations for every bundled input. |

## Set up a fresh server

From the repository root, with `uv` available and an NVIDIA GPU/driver supporting
the pinned CUDA 12.8 training build:

```bash
uv venv --python 3.10 .runtime/venv
uv pip install --python .runtime/venv/bin/python \
  --index-strategy unsafe-best-match -r requirements-training.lock.txt
source .runtime/venv/bin/activate
export HF_HOME="$PWD/.runtime/hf-home"

export TEXT_JEPA_BACKBONE="$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('FacebookAI/roberta-base', revision='e2da8e2f811d1448a5b465c236feacd80ffbac7b', allow_patterns=['*.json','*.txt','*.safetensors']))")"

python scripts/prepare_portable_training.py verify-data
```

The data verification command uses only the Python standard library, so it can
also run before installing dependencies. No Delta directories, Slurm, Codex
session, ALFWorld installation, or old checkpoints are needed for these commands.
The existing `launch_*` scripts remain the historical Delta workflows; use the
portable preparation commands below on a standalone server.

## Train a fresh world model

```bash
python scripts/prepare_portable_training.py world-model \
  --run-dir runs/my_new_world_model

python -u runs/my_new_world_model/source/scripts/train_updates.py \
  --run-dir runs/my_new_world_model --max-seconds 2147483647
```

Preparation verifies the data, freezes the current training source, and writes
the run config, local paths, source hashes, and official training-ID allowlist.
It does not start training. Choose a new descriptive directory for every run;
preparation refuses existing directories. The training command uses the existing
fixed-update trainer, including restart checkpoints and saved measurements. If
interrupted, rerun the training command to resume its latest checkpoint.

The locked recipe in `configs/rollout_probes.json` uses 64 windows per update,
6,000 updates, a peak LR of 0.001, and a 600-update warmup followed by cosine
decay. Weight-50 SIGReg pools the four encoded state positions into one batch of
256 vectors. The 64-dimensional residual predictor rolls forward three steps.
The sampler shuffles windows from training games only. Each checkpoint records
the split checksum. The recurring 64-window diagnostic uses training examples.

A local ModernBERT-base snapshot can be selected with `--backbone`. Preparation
uses its native 8,192-token context in training and probe extraction. Both models
reserve room for special tokens and use the goal-preserving sliding window when
a history exceeds the budget. Supply `--initial-checkpoint` with a matched
step-zero checkpoint to reuse the initial trainable modules and random states.

## Evaluate the four checkpoints

Install the simulator assets with `scripts/setup_conda_env.sh` and source
`env-train.sh` to set `ALFWORLD_DATA`. After training, run:

```bash
python scripts/prepare_portable_training.py probes \
  --training-run runs/my_new_world_model --run-dir runs/my_probes
python -u runs/my_probes/source/scripts/run_rollout_probes.py --run-dir runs/my_probes
```

Replay verifies observations and transition outcomes against the active corpus.
At each checkpoint, fit two standardized affine readouts on current training
states. On validation games, encode each starting history once and advance the
latent with recorded actions. At horizon zero every validation state is eligible,
including terminal states. Each later horizon includes only starts with enough
remaining actions. Compare rollout, actual future encoding and copied starting
state on identical targets. Changed subsets compare the endpoint label with the
start label for each probe. Scores pool eligible starts, and macro F1 averages
over the training label vocabulary with zero for undefined F1.

Local runs contain restart checkpoints, replay journals, feature shards and
readouts. The probe directory also contains `rollout_all.png`,
`rollout_changed.png`, `rollout_metrics.csv` (including sample/game counts), and
`rollout_metrics.json` (including per-label supports and scores).
