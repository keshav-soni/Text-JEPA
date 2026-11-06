# Text-JEPA: A Latent World Model for Textual Environments

**CS 546 Project**  
**Authors:** Shubham Kumar, Qianwen Wei, Keshav Soni (UIUC)

---

## Overview

Text-JEPA explores Joint-Embedding Predictive Architectures (JEPA) for text-based interactive environments. Traditional generative world models (e.g., Word2World) predict future observations token-by-token in natural language space, incurring heavy computational cost and forcing the model to reconstruct unpredictable, irrelevant rendering details. 

Text-JEPA learns action-conditioned dynamics directly in a compact abstract latent space ($\mathbb{R}^{64}$), predicting future latent states $\hat{z}_{t+1}$ conditioned on action representations $a_t$.

---

## Phase 1: Baseline Architecture

- **Observation Encoder ($\psi_O$):** Frozen `roberta-base` ($D' = 768$) $\to$ Learned Attention Pooling $\to$ Linear Projection ($768 \to 64$) $\to$ $z_t \in \mathbb{R}^{64}$.
- **Action Encoder ($\psi_A$):** Frozen `roberta-base` $\to$ Learned Attention Pooling $\to$ Linear Projection ($768 \to 64$) $\to$ $a_t \in \mathbb{R}^{64}$.
- **Predictor ($P$):** 3-layer MLP with GELU activations: $128 \to 512 \to 512 \to 64$.
- **Multi-step Rollout:** $K = 3$ autoregressive rollout steps in latent space with discounted MSE loss.
- **Regularization:** SigReg (Sketched Isotropic Gaussian Regularizer) to prevent representation collapse without needing EMA target encoders.
- **Target Environment:** ALFWorld text environment.

---

## Directory Structure

```
Text-JEPA/
├── configs/                  # Experiment configuration files (.yaml)
├── data/
│   ├── trajectories/         # Offline trajectory storage (.jsonl)
│   ├── dataset.py            # PyTorch sliding-window dataset
│   └── tokenizer_utils.py     # Goal-preserving interaction history formatting
├── scripts/                  # Runtime setup and environment checks
├── models/
│   ├── encoders.py           # Observation and Action Encoders (RoBERTa + Head)
│   ├── predictor.py          # 3-layer MLP Dynamics Predictor
│   └── text_jepa.py          # Full model orchestrator
├── losses/
│   ├── prediction_loss.py    # Multi-step rollout MSE loss
│   └── sigreg.py             # Sketched Isotropic Gaussian Regularizer
├── tests/                    # Unit and integration tests
├── train.py                  # Model training script
└── evaluate.py               # Evaluation with Identity & Action-Scramble baselines
```

---

## Setup & Quickstart

```bash
# 1. Install the text-only ALFWorld runtime (Python 3.10, managed by uv)
bash scripts/setup_env.sh
source env.sh

# Fetch only official game definitions, build split manifests, and check reset/step
python scripts/prepare_alfworld.py --download --stage-local --smoke-test

# Check setup and split isolation (no model download or trajectory collection)
python -m pytest tests/test_alfworld_setup.py

# 2. Install training dependencies when preparing to train
uv pip install -r requirements.txt

# 3. Run unit tests
pytest tests/
```

On Delta, `env.sh` follows the `belief_lewm` setup: the virtualenv lives in
`.venv`, while ALFWorld assets and Hugging Face/uv caches live under
`/work/hdd/bgzj/skumar4/text-jepa`. Source it after `~/.bashrc` to override the
home shell's cache paths. No changes to `~/.bashrc` are required. Set
`TEXT_JEPA_RUNTIME_ROOT` before sourcing it to select another runtime location.

`requirements-alfworld.txt` records direct dependency constraints;
`requirements-alfworld.lock.txt` pins the complete verified runtime installed by
`setup_env.sh`. Training dependencies remain separate in `requirements.txt`.

`prepare_alfworld.py` downloads only official JSON metadata and compiled TextWorld
games, plus the package's PDDL/grammar logic. It records asset URLs/checksums in
`$ALFWORLD_DATA/downloads/sources.json` and full game/trial IDs under
`$ALFWORLD_DATA/manifests/`. The manifests use the official ALFWorld loader and
fail on duplicate IDs, overlapping splits, or empty game sets. The smoke test
resets one game and issues `look`, with no expert enabled and no trajectory saved.
On Delta, `--stage-local` verifies the same official archives under node-local
`/tmp` to avoid slow shared-filesystem scans, then saves the manifests to the
persistent data directory. Temporary files are removed on completion. Omit
`--download` when rebuilding manifests from already installed assets.

## Agent-G2 training trajectories

The production data source is the ALFWorld file from
[Agent-G2](https://huggingface.co/datasets/xiamoent/Agent-G2-ALFWorld-Webshop-sft-data),
pinned to revision `b7df19d089710a581c1d7bdd1127379ae7f2d72d` and its exact Git
blob. The importer downloads only `alfworld_sft_data.jsonl`. No expert policy is
invoked; the downloaded actions are replayed in the actual ALFWorld TextWorld
environment with the same non-expert wrappers as `AlfredTWEnv`.

```bash
source env.sh
# Downloads the pinned file and audits every record; no environment replay.
python scripts/import_agentg2.py --audit-only
# Five distinct training games per task type; full replay stops if this fails.
python scripts/import_agentg2.py --pilot-only
# Inside a compute-node allocation: reuses journal records and replays all traces.
python scripts/import_agentg2.py --workers 16
# Independently verify final exports against manifests, source actions, and game hashes.
python scripts/verify_agentg2.py --check-observations
```

Every record must match an exact full game/trial ID in the verified official
training manifest. Unknown, malformed, seen-validation, unseen-validation, and
task-type-mismatched records stop the import before replay. Exact duplicate
`(game ID, action sequence)` pairs are merged; distinct trajectories for the same
game are retained. All successful, replay-verified data is for training; there is
no 90/10 split and no validation trajectory export.

Raw downloads, audit reports, pilot selection/results, the append-only replay
journal, progress, and final reports live under
`$TEXT_JEPA_RUNTIME_ROOT/datasets/agentg2/b7df19d08971/`. The final files are:

- `alfworld_train.jsonl`: successful replayed episodes, compatible with the existing dataset.
- `failures.jsonl`: failed or partial replays, excluded from the training export.
- `audit.json`: complete source-ID admission, duplicate, and coverage accounting.
- `report.json`: replay success, coverage, lengths, transitions, and three-step windows.
- `provenance.json`: source and game-archive hashes, manifest hashes, runtime
  versions, seed, and replay implementation fingerprint.

The replay journal allows interrupted runs to resume without repeating completed
trajectories. Changed source, manifests, assets, runtime, or importer code require
a new output directory (or preservation of previous artifacts under `archive/`).
Worker processes restart every 25 trajectories to bound native parser/state
caches. Production replay belongs on compute nodes; `scripts/run_agentg2.slurm`
requests a short allocation on the A40/A100 queues. The current frozen importer,
job command, logs, monitor PID/session, and notification receipts are recorded in
`runs/replay_v3/` under the data output directory. `scripts/watch_agentg2.py`
delivers completion/failure events to the originating assistant thread.
Games are staged in node-local `/tmp` for replay; source
actions are only stripped of surrounding whitespace, with no action aliases or
repairs. A pilot failure stops the full run for inspection.

Each episode contains `task_id`, `trajectory_id`, `task_desc`, `task_type`, and
`steps`. Every observation comes from a real environment reset/step, and the task
instruction comes from reset feedback. Transition records contain the executed
and original source action, reward, validity, no-op, done, and success signals; the final
observation has `action: null`. Environment `won` determines success. Source
reasoning and source-provided observations never enter the training export.
Invalid commands that produce real environment no-ops are retained and replay
continues unchanged; final environment success determines training inclusion.
The reports count these transitions and the successful trajectories containing
them. Earlier strict-pilot artifacts are preserved under `archive/replay_v1/`,
and the successful serial no-op pilot under `archive/replay_v2_serial/`.

After a completed replay, link its training export to the path expected by
`configs/baseline_alfworld.yaml`:

```bash
ln -s "$TEXT_JEPA_RUNTIME_ROOT/datasets/agentg2/b7df19d08971/alfworld_train.jsonl" \
  data/trajectories/alfworld_train.jsonl
```

No model training is launched by the importer. The optional validation file is
not generated.

The installed manifests contain 3,553 train, 140 `valid_seen`, and 134
`valid_unseen` games. Both official validation sets remain excluded from this
training corpus. See the [official dataset documentation](https://github.com/alfworld/alfworld/blob/master/alfworld/data/README.md)
and [previous project's split mapping](https://github.com/skumar-ml/belief-world-models/blob/master/tasks/alfworld.py).

### Verified corpus

The pinned Agent-G2 release replays successfully on all **3,553 training games**,
with **25,148 real environment transitions**, including **66 flagged invalid-action
no-ops across 52 trajectories**. No seen-validation, unseen-validation, or unknown
game IDs enter the corpus. All accepted data is for training; the dataset yields
**18,042 windows** at the current three-step horizon.

Replay stops at actual environment termination. Fourteen source actions followed
already-successful terminal states and are not executed; the original sequences
remain in the raw source and each episode records `unused_source_actions`.
Independent checks cover all exported records, and seven trajectories covering
all six task types plus a no-op example match the upstream ALFWorld Gym API on
all 55 checked transitions. See `verification.json` and `report.json` in the
runtime data directory. No model training has been started.
