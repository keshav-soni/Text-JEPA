# Portable training inputs

This directory contains the data needed to train a new Text-JEPA world model
and fit the existing holding/receptacle state probes on another server. None
of the trajectory files is an external symlink. No trained model checkpoints,
probe weights, feature tensors, Python environments, or pretrained model weights
are bundled. Install the dependencies and download the pinned RoBERTa backbone
once on the destination server.

## Included data

| Path | Purpose |
| --- | --- |
| `trajectories/alfworld_train.jsonl` | Active expanded corpus: 5,567 trajectories and 42,078 K=3 windows. |
| `trajectories/alfworld_agentg2_train.jsonl` | Original corpus: 3,553 trajectories and 18,042 K=3 windows. Also the fixed probe corpus. |
| `trajectories/alfworld_agenttraj_l_train.jsonl` | All added AgentTraj-L trajectories, including explicitly translated placement commands. |
| `trajectories/alfworld_agenttraj_l_unchanged_train.jsonl` | Added trajectories whose original commands replay unchanged. |
| `trajectories/alfworld_agenttraj_l_translated_train.jsonl` | Added trajectories with the documented placement-command translation. |
| `probes/holding_receptacle/labelled_trajectories.jsonl.gz` | Oracle labels from verified ALFWorld replay of the original corpus. Lossless gzip, expanded automatically into a new probe run. |
| `probes/holding_receptacle/split.json` | Original seed-42, task-ID-disjoint probe fitting/evaluation assignment. |
| `probes/holding_receptacle/labels_summary.json` | Label policy, source hashes, and counts. |
| `probes/holding_receptacle/examples.jsonl.gz` | Original example ordering, labels, and tokenized-input hashes; no embeddings. |
| `manifests/alfworld/` | Original official game manifests, with relative game paths and unchanged hashes. |
| `provenance/` | Source revisions, admission/replay audits, and translation ledger. Original paths here are historical provenance, not runtime dependencies. |
| `training_inputs.json` | SHA-256 hashes, sizes, and original locations for every bundled input. |

All world-model trajectories belong to the official ALFWorld training split.
World-model training uses the whole selected corpus, with **no held-out split**.
The probes retain their existing separate fitting/evaluation assignment within
the original training corpus, even when the world model is trained on the
expanded corpus. Probe evaluation is not official held-out-game evaluation.
Location labels are multilabel: every colocated receptacle type is true; no
receptacle gives the all-zero target. Labels never enter the model's text input.

The ALFWorld executable games and replay journals are unnecessary for training
from these inputs. To collect or relabel data later, use `scripts/setup_env.sh`
and `scripts/prepare_alfworld.py --download`; the original complete replay records
remain at the source locations recorded in the input manifest.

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

The default recipe is `configs/full_corpus_horizon_mean_sigreg_50.json`: seed 42,
batch 64, peak LR 1e-3, 3,000 updates, 300-update warmup/cosine, state/action
dimensions 64/64, predictor width 512, and horizon-mean SIGReg weight 50 with no
batch multiplier. This is 192,000 processed windows. The 768-dimensional-state,
64-dimensional-action, predictor-width-1024 recipe is available with
`--config configs/full_corpus_state_768_sigreg_50.json`. To use the original
corpus, pass `--dataset data/trajectories/alfworld_agentg2_train.jsonl` and use
a distinct experiment name. Such a new run uses the current horizon-mean SIGReg
implementation, not the historical initial-state-only objective.

## Fit probes after training

```bash
python scripts/prepare_portable_training.py probes \
  --checkpoint runs/my_new_world_model/checkpoints/latest.pt \
  --run-dir runs/my_new_state_probes

python -u runs/my_new_state_probes/source/scripts/train_state_probes.py \
  --run-dir runs/my_new_state_probes
```

The checkpoint here is produced by your new training run. No old checkpoint is
required. Preparation copies the original split and decompresses the saved
labels, checking their hashes. The probe trainer freezes the supplied encoder,
verifies the original tokenized-input hashes, extracts new features on the GPU,
then fits the same CPU float64 regularized linear readouts. Both supplied model
widths and their recorded checkpoint update counts are supported. Normalization
and label vocabulary use probe-fitting frames only; labels and splits are not
regenerated. The output directory contains readouts, predictions, learning
records, and scores. Existing next-state evaluation scripts remain available
for later analyses of the newly trained models.

The `runs/` and `.runtime/` directories are ignored by Git. The bundled data and
recipes are eligible for Git inclusion; nothing has been committed. A clone
contains them only after you add and commit them yourself. Copy the current
working directory if migrating before that.
