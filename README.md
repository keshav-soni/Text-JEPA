# Text-JEPA: A Latent World Model for Textual Environments

**CS 546 Project**  
**Authors:** Shubham Kumar, Qianwen Wei, Keshav Soni (UIUC)

---

## Overview

For migration or fresh training on another server, the repository now bundles
the original and expanded trajectory corpora, verified oracle probe labels,
the unchanged probe split, game manifests, and provenance. See
[portable training data and commands](data/README.md). These inputs are actual
repository files, with no dependency on `/work` symlinks. Checkpoints are not
bundled. The portable preparation script supports fresh world-model training
and probes without Delta or Slurm.

Text-JEPA explores Joint-Embedding Predictive Architectures (JEPA) for text-based interactive environments. Traditional generative world models (e.g., Word2World) predict future observations token-by-token in natural language space, incurring heavy computational cost and forcing the model to reconstruct unpredictable, irrelevant rendering details. 

Text-JEPA learns action-conditioned dynamics directly in a compact abstract latent space ($\mathbb{R}^{64}$), predicting future latent states $\hat{z}_{t+1}$ conditioned on action representations $a_t$.

---

## Phase 1: Baseline Architecture

- **Observation Encoder ($\psi_O$):** Frozen `roberta-base` ($D' = 768$) $\to$ Learned Attention Pooling $\to$ Linear ($768 \to 1024$) $\to$ BatchNorm1d $\to$ GELU $\to$ Linear ($1024 \to 64$) $\to$ unnormalized $z_t \in \mathbb{R}^{64}$.
- **Action Encoder ($\psi_A$):** Shared frozen `roberta-base` $\to$ separate Learned Attention Pooling $\to$ Linear ($768 \to 1024$) $\to$ LayerNorm $\to$ GELU $\to$ Linear ($1024 \to 64$) $\to$ unnormalized $a_t \in \mathbb{R}^{64}$.
- **Predictor ($P$):** Residual next-state prediction, $\hat z_{t+1} = z_t + \mathrm{MLP}([z_t; a_t])$, with a GELU MLP: $128 \to 512 \to 512 \to 64$.
- **Multi-step Rollout:** $K = 3$ autoregressive rollout steps in latent space with discounted MSE loss.
- **Regularization:** SIGReg encourages diversity in observation latents. Prediction targets are detached; there is no EMA encoder.
- **Target Environment:** ALFWorld text environment.

---

## State, prediction, and regularization

Each state input is the goal plus an observation/action history ending at the
current observation. The current action is encoded separately. History formatting
retains the goal and initial observation and removes older intermediate turns
when needed; the default history budget is 510 tokens, with a final observation
limit of 512 and action limit of 32.

RoBERTa is shared and frozen. Its contextual token features are computed without
autograd; the training loop also keeps it in evaluation mode. Each trainable
pooling head scores tokens with a learned query, masks padding, and forms a
weighted sum. The observation and action heads use different pooling queries
and projections.

The observation head is attention pooling followed by
`Linear(768, 1024) -> BatchNorm1d(1024) -> GELU -> Linear(1024, 64)`.
There is no normalization or activation after the final Linear. This final state
is used by **the predictor, future-observation targets, and SIGReg**. The separate
action head uses attention pooling followed by
`Linear(768, 1024) -> LayerNorm(1024) -> GELU -> Linear(1024, 64)`.
`use_layer_norm` controls only its hidden LayerNorm. Action embeddings have no
final normalization and are independent of other actions in the batch in both
training and evaluation. Actions learn through prediction loss and do not receive
SIGReg.

BatchNorm uses batch statistics and updates running statistics during training,
including future observation forwards used by SIGReg.
Evaluation uses fixed running statistics. A singleton training batch uses running
statistics without updating them, preserving every record and retaining gradients
through the affine parameters and projection. Larger training batches use ordinary
BatchNorm1d behavior.

The predictor concatenates a state and action latent and applies
`128 -> 512 -> GELU -> 512 -> GELU -> 64` to predict a state change. The transition
returns `z_next = z_current + delta_z`; each predicted next state is fed back into
the autoregressive three-step rollout. The residual is added to the current
predicted state at every horizon. A zero residual therefore preserves the state.
The MLP retains its standard initialization. Losses and diagnostics compare full
next-state predictions against full encoded targets. The prediction objective sums mean
squared errors at horizons 1, 2, and 3 (the default discount is 1). Targets use the
same observation encoder, including the new output projection. Future observations
are encoded with gradients enabled for SIGReg, and detached copies are supplied
to the prediction loss. Prediction gradients pass through the initial state,
action heads, and all predictor steps; they do not pass through future targets.
Stop-gradient alone does not prevent collapsed representations.

SIGReg is applied across the batch separately at the initial observation and
each encoded future horizon, then averaged over all `K+1` time positions:
`L = L_pred + lambda_sigreg * mean_k(SIGReg(z_{t+k}))`, for `k = 0, ..., K`.
For `K=3`, all four observation positions have equal weight. Predicted rollout
states do not receive a direct SIGReg term. The loss wrapper accepts `[B, D]`
or `[T, B, D]`; time positions are never pooled into a larger batch. It adapts
[LeWM's upstream implementation](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py),
vendored in `losses/lewm_sigreg.py` with its MIT license in
`LICENSES/lewm-MIT.txt`. The wrapper supplies all observation time slices to its
`[T, B, D]` interface. Its representation diagnostics are computed within each
time slice and averaged over time (including each slice's min/max dimension std).

The upstream defaults are 1,024 fresh random unit directions and 17 trapezoidal
frequency knots from 0 to 3, with symmetry accounting for negative frequencies.
It compares each empirical projected characteristic function to the standard
normal characteristic function, weights by `exp(-t^2 / 2)`, **multiplies the entire
discrepancy by batch size** in the original LeWM code. Our implementation removes
that multiplication entirely and averages the unscaled discrepancy over
directions and time. Only the random
**directions** are unit normalized; input embeddings are not standardized. The
frequency grid and weights are registered buffers moved to the training device.

The old implementation's pairwise normalization error is eliminated by using
upstream's empirical means directly. The corrected closed-form mean discrepancy
has also been replaced: upstream integrates over a finite frequency interval,
uses an unnormalized Gaussian window. We retain that quadrature and remove its
batch multiplier; current loss values therefore differ from earlier scaled runs. `sigreg_alpha` is replaced by `sigreg_knots`; projection count
is now 1,024. The default `lambda_sigreg` is 1; the larger training comparison uses weights 1 and 10.
Singleton-batch diagnostics use population standard deviation and remain finite.

This adopts the upstream **regularizer**, not LeWM's full training objective:
Text-JEPA keeps detached prediction targets and sums prediction MSE over three
rollout horizons. Both regularize all encoded observation time positions;
LeWM does not detach its prediction targets. Existing published runs used only
initial-state SIGReg; this implementation change does not alter their recorded
objectives or results.

At default dimensions, each encoder head has 855,872 trainable parameters,
and the predictor has 361,536: **2,073,280 total**.

The previous 64-dimensional LayerNorm/Linear output was confined to an affine
subspace with at most 63 independent dimensions. The observation head now
normalizes a wider 1,024-dimensional hidden representation across the batch,
applies GELU, and projects down to 64 dimensions. It has no analogous structural
63-dimensional output constraint; a deterministic capacity test checks that the
centered output can have rank 64. This permits, but does not guarantee, learning
a suitable Gaussian distribution.

The model predicts continuous embeddings. There is no observation decoder,
reward/value head, action policy, or implemented latent planner. Evaluation
provides prediction MSE, an identity baseline, action scrambling, and latent
spread/effective-rank diagnostics; these do not themselves measure ALFWorld task
success. The encoder/predictor setup also differs from LeWM's fully trainable,
no-stop-gradient visual model.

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

# 2. Build the separate pinned CUDA training runtime on local disk
bash scripts/setup_training_env.sh
source env-train.sh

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

The original Agent-G2 corpus uses the ALFWorld file from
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

A uniform sample of 100 trajectories (seed 42), measured with the actual RoBERTa
tokenizer and no truncation, contains 714 transitions and 814 history prefixes.
Full histories have median 405.5, 95th percentile 598.7, and maximum 735 text
tokens; 15/100 exceed the 510-token budget. Across all prefixes, 43/814 (5.3%)
exceed 510. Accounting for overlapping training windows and future-target uses,
101/2,056 history uses (4.9%) exceed 510, compared with 160/2,056 (7.8%) at 480.
These counts exclude two special tokens and include goals, observation/action
labels, executed actions, and terminal observations. They describe this sample,
not a bound on the entire corpus. The truncation algorithm is unchanged.

The sample manifest, tokenizer revision, dataset hash, summary statistics, and
per-history counts are in `reports/alfworld_history_tokens_seed42_n100/`.
With training dependencies installed, reproduce the analysis using:

```bash
python scripts/analyze_history_tokens.py --sample-size 100 --seed 42 \
    --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b \
    --output reports/alfworld_history_tokens_seed42_n100
```

Replay stops at actual environment termination. Fourteen source actions followed
already-successful terminal states and are not executed; the original sequences
remain in the raw source and each episode records `unused_source_actions`.
Independent checks cover all exported records, and seven trajectories covering
all six task types plus a no-op example match the upstream ALFWorld Gym API on
all 55 checked transitions. See `verification.json` and `report.json` in the
runtime data directory. GPU profiling and sweep run locations are recorded
in `reports/latest_training_pilot.txt`.


### Retired low-weight results

All results with SIGReg weights below 1 were deleted at the user's request,
including the historical scaled sweep, its candidate folders, generated archives,
and original work-run metrics (job 23588052). The earlier unscaled pilot
23605737 also remains deleted. Batch 16 and LR 1e-4 results remain retired.
Deletion records and fingerprints are in `results/archive/retired_runs.json`;
do not regenerate these artifacts. The weights-1/10 pilot below remains available.
The shared model cache, CUDA runtime, and real ALFWorld dataset are preserved.

Mean latent standard deviation is the arithmetic mean, over the 64 latent
coordinates, of each coordinate's standard deviation across examples. Training
curves use population standard deviation within the training batch; final probes
use sample standard deviation across the 64 probe examples. This measures
marginal spread, not independent dimensions or predictive usefulness. A value
near one matches the intended standard-normal marginal scale but can coexist
with highly correlated coordinates; inspect effective rank and mean norm too.


### SIGReg weights 1 and 10 sweep

The fresh user-authorized sweep, job **23608251**, completed all eight
candidates on an A40 in **5 minutes 34 seconds**, without OOMs or nonfinite metrics. The eight combinations are batch sizes
`32, 64`, learning rates `3e-4, 1e-3`, and SIGReg weights `1, 10`. It uses the
current **unscaled SIGReg** implementation with no batch multiplier. The deleted
unscaled pilot 23605737 remains retired; this is a distinct experiment named
`lr_batch_sigreg_weights_1_10`.

The same 256 training trajectories, ordered 1,024-window pool, seed 42, 64-window
in-training-pool probe, and 10% linear-warmup/cosine schedule are retained.
Each candidate starts from identical trainable parameters and BatchNorm buffers.
Memory/timing probes also use the requested grid's first LR and weight, rather
than a retired setting. No official validation/test episodes are used.
The frozen source and exact grid are recorded in `run.json`, with persistent
monitor PID/session ID and notification receipts in `monitor.json`.

Per-candidate loss curves, CSVs, and READMEs are verified and published under
`results/alfworld/text-jepa/lr_batch_sigreg_weights_1_10/` and its candidate folders. The publisher command in the run manifest includes
all requested LR and SIGReg-weight values, overriding historical export filters.


All SIGReg figure panels now plot the unweighted discrepancy **without a batch
multiplier**, using the `sigreg_discrepancy` CSV column. The current
`sigreg_discrepancy` equals `raw_sigreg_loss` directly. Historical scaled results
have been retired and deleted.

The weights-1/10 pilot has two useful candidates: LR **3e-4**, batch **32**, weight
**10** has the best prediction/identity ratio (0.509, a 49.1% error reduction),
while LR **1e-3**, batch **32**, weight **10** has stronger measured action
sensitivity (10.8% scrambling penalty), a 37.9% identity-error reduction, and
higher effective rank (20.8 versus 19.7). These single-seed, training-pool results
show a fit/action-sensitivity tradeoff, not a converged or held-out selection.
The pilot itself did not start larger training. Median end-to-end batch timing is approximately
0.94/1.90 seconds at batch 32/64; maximum-length memory probes remain 1.11/1.72
GiB allocated. Original scientific logs remain in the work run, and final
analysis and publication-verification records are linked from the result catalog.


### Full-corpus, 1,000-update training

The selected recipe is batch **64**, peak LR **1e-3**, SIGReg weights **1** and
**10**, with **no batch multiplier**. Each candidate starts fresh with seed 42
and identical shuffled full-corpus batch ordering; the pilot heads are not reused.
The 3,553 real training trajectories yield 18,042 three-step windows. Each run
processes 64,000 windows (about 3.5 passes), shuffling each epoch and dropping its
incomplete final batch. No official validation/test episodes or held-out split.
The existing 510-token text budget, residual predictor, AdamW weight decay .01,
gradient clipping 1.0, and FP32 precision remain unchanged. The LR schedule is
100 updates of linear warmup followed by cosine decay through update 1,000.

`scripts/train_updates.py` drives the exact update budget through the existing
training step. It saves a rolling restart checkpoint every 25 updates and retains
checkpoints plus fixed 64-window training-pool probes every 100 updates.
Checkpoints include trainable modules, BatchNorm buffers, optimizer, scheduler,
and RNG states; the frozen backbone is referenced separately. Mechanical restarts
resume the same frozen source and batch schedule, rolling logs back to the last
atomic checkpoint. `scripts/launch_update_training.py` queues on both A40 and A100
partitions and attaches persistent event notifications. The initial GPU run also
exercises checkpoint/resume after updates 2 and 4 before continuing.

The study and run directories are linked by `reports/update_training` and recorded
in `reports/latest_update_training.txt`. `run.json` stores the exact publisher and
resume commands; `study.json` stores the aggregate comparison command.
Completed per-weight results will be published under
`results/alfworld/text-jepa/full_corpus_1000_updates_sigreg_1/` and
`full_corpus_1000_updates_sigreg_10/`, followed by
`full_corpus_1000_updates_sigreg_comparison/`. Every completed folder contains
`README.md`, `metrics.csv`, and `convergence.png`; detailed verification stays in
the result archive. Do not treat training probes as held-out evaluation.


Both 1,000-update runs completed successfully: weight 1, job **23608632** (A100),
and weight 10, job **23608700** (A40). The [completed comparison](results/alfworld/text-jepa/full_corpus_1000_updates_sigreg_comparison/README.md)
includes verified per-candidate and aggregate curves, CSVs, and checkpoint links.
In that initial 1/10 comparison, **weight 10 was stronger**: final training-pool
prediction/identity is 0.411 versus 0.656 for weight 1, effective rank is 33.52
versus 21.88, action-scrambling penalties are 156.9% versus 74.5%, and latent std
is 1.020 versus 1.113. Neither run shows variance collapse; neither establishes
held-out generalization. No additional training was launched.

There were no OOMs or nonfinite values. Median compute plus collation is
1.602 s/update on A100 (weight 1) and 1.939 s/update on A40 (weight 10), with
peak allocated memory 1.715/1.708 GiB. Different GPU types prevent attributing
timing differences to SIGReg weight. All 2,000 update records, 22 probe rows,
training-ID isolation, complete schedules and final checkpoints were verified;
the two runs use identical batch orders and no SIGReg batch multiplier.


The user extended the same recipe to **SIGReg weights 25 and 50**, 1,000 updates
apiece, seed 42, batch 64, peak LR 1e-3, 100-update warmup/cosine, and no batch
multiplier. New jobs are **23609403** (25) and **23609404** (50),
queued on both A40/A100 partitions with persistent notification monitors.
`reports/update_training` now points to this extension study. The completed
weight-10 run is reused; no duplicate baseline is trained. The active new
comparison will plot **10, 25 and 50**. Weight-1 results, checkpoints and CSV
records remain preserved, while the existing comparison figure hides weight 1.
The final extension result will use the distinct experiment name
`full_corpus_1000_updates_sigreg_10_25_50_comparison` and retain all supplied
candidates in its metrics CSV, including weight 1 hidden from the figure.


A separate batch-size study is now authorized for **SIGReg 10, batches 64 and
128, 1,000 updates each**, peak LR 1e-3, seed 42, and the same 100-update linear
warmup/cosine schedule. The completed batch-64 run is reused; only batch 128 is
new. Both use true per-device batches, without gradient accumulation or a
SIGReg batch multiplier. The fixed 64-window training probe and official
training corpus match the baseline. Exposure is **64,000 versus 128,000 windows**
(about 3.5 versus 7.1 passes); equal updates do not control data exposure. At equal
windows, optimizer-update count and learning-rate schedule phase differ.

The batch-128 A40 interactive preflight (23609509) passed four updates, peaking
at 2.908 GiB allocated / 4.516 GiB reserved, with median compute plus collation
3.719 s/update. Its exit 75 is an intentional checkpoint stop. Production job
**23609618**, requested on both A40/A100 batch partitions for 67 minutes, resumes
that checkpoint at update 4 for the remaining 996 updates; it does not start a
new training budget. Persistent monitor PID/session **1994876** has verified
notification delivery. `reports/batch_comparison` and
`reports/latest_batch_comparison.txt` identify the separate study; the concurrent
weight-25/50 study remains under `reports/update_training`.

The completed batch comparison will have its own experiment:
`results/alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_batch_64_128_comparison/`.
Its figure shows total loss, prediction, raw SIGReg, and representation diagnostics
against optimizer updates, plus loss panels against processed windows. Legends,
score tables, and CSVs distinguish both batch size and actual training exposure.
Per-candidate batch-128 results will be published under
`full_corpus_1000_updates_sigreg_10_batch_128/`. Existing results are preserved.


The weight-25/50 extension has now completed: jobs **23609403** and **23609404**,
1,000 updates each on A40, without OOMs or nonfinite values. Per-candidate and
[10/25/50 comparison artifacts](results/alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_25_50_comparison/README.md)
are independently verified. Final prediction/identity is **0.4106 / 0.3343 / 0.2948**,
effective rank **33.52 / 39.55 / 41.76**, action-scrambling penalty
**156.9% / 184.3% / 213.0%**, and latent std **1.020 / 1.007 / 1.014**, respectively.
Weight 50 is the strongest final training-probe candidate, provisionally; raw
prediction MSE improves only 3.29% relative to weight 10, and the identity-error
denominator increases. Learned target geometry and one training-pool seed limit
the conclusion. All three use 64,000 windows; weight 1 remains preserved but
hidden from the figure. The separate batch-128 study is complete under job **23609618**; its comparison is linked below.


The separate **SIGReg-10 batch-64/128 study is complete**. Job **23609618**
finished all 1,000 updates; the four-update preflight was resumed without
repeating updates. [Verified comparison and curves](results/alfworld/text-jepa/full_corpus_1000_updates_sigreg_10_batch_64_128_comparison/README.md)
show both optimizer-update and processed-window views. Batch 128's final
prediction/identity is **0.38751** versus **0.41063**, effective rank **35.13**
versus **33.52**, and scrambling penalty **176.13%** versus **156.94%**.
It processes twice as many windows (**128,000 versus 64,000**) and takes about
twice as long (**3.804 versus 1.939 s/update**, including collation, both A40).
Peak allocated memory is **2.920 versus 1.708 GiB**; no OOMs or nonfinite values.
At the common 64,000-window point, batch 64 is slightly stronger on the probe
ratio (**0.41063 versus 0.42270**). Batch 64 remains the more economical default
from this single-seed training-only screen; the comparison does not isolate
batch size from exposure, schedule phase or learned target geometry. Both
candidate and aggregate CSVs, source hashes, checkpoints, schedules and plots
are verified. All currently authorized Text-JEPA training studies are complete;
no additional training was launched.

### Linear state probes on the existing training corpus

The state-probe workflow compares the completed **batch-64, SIGReg-10/25/50,
1,000-update** encoders with two supervised affine readouts: **holding anything**
and **all co-located receptacle types**. The encoder remains frozen. A deterministic,
task-type-stratified split assigns **2,842 training trajectories to probe fitting**
and **711 to probe evaluation** (seed 42), grouping by game ID. Both partitions
come from the encoder's original training corpus; this is not unseen-game
evaluation of JEPA. No official validation/test trajectories are used.

[Relabeling](scripts/label_alfworld_states.py) replays the original actions and
checks every observation and transition outcome before attaching simulator
labels to a separate trajectory copy. Labels align with observation t, before
action t; the original training export is preserved. The starting middle-of-room
position has every receptacle-type label false, with additional location scores
excluding states away from receptacles. Every type at the agent's simulator
position is labeled true, including positions shared by different types.
[Feature extraction and probe fitting](scripts/train_state_probes.py) preserve
the training history format, use saved BatchNorm evaluation statistics, cache
all three frozen representations, and fit independent, training-standardized
sigmoid linear outputs with fixed L2 regularization and a 0.5 threshold.
There is no probe hyperparameter
selection using the 20% evaluation partition.

[Launch script](scripts/launch_state_probes.py) performs an interactive A40/A100
preflight before production. [Persistent monitoring](scripts/watch_state_probes.py)
queues assistant events and continues through independent result export.
[Publication](scripts/publish_state_probes.py) recomputes predictions from cached
features and saved readout weights, rescores confusion matrices, and verifies
the compact CSV, convergence PNG and README. Raw labeled data, features,
readout weights, source snapshots, split manifests and monitor receipts remain
under `/work/hdd/bgzj/skumar4/text-jepa/probe-runs/`; project results use the
experiment name `linear_state_probes_holding_receptacle_sigreg_10_25_50`.

The first state-probe study is **complete and independently verified** (job
**23613318**). All 3,553 trajectories replayed exactly, producing **28,701 states**
and **27 receptacle-type outputs**, including **1,108 states with multiple types**.
The 80/20 trajectory split contains 22,946 fitting states and 5,755 evaluation
states, with zero game overlap. [Comparison, CSV and convergence curves](results/alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_10_25_50/README.md)
and individual candidate folders are published. For encoder SIGReg 10/25/50,
holding evaluation accuracy is **73.52% / 76.54% / 76.32%** (majority: **53.15%**).
On the 5,044 evaluation states at a receptacle, location macro positive F1 is
**49.28% / 53.90% / 55.59%**, and exact-set accuracy is **40.11% / 43.75% / 46.47%**.
Weight 50 gives the strongest location readout in this comparison; weights 25
and 50 are close for holding. This is probe evaluation within the encoder's
training corpus, with a fixed split and seed; it does not isolate memory from
current textual cues or demonstrate generalization to new JEPA environments.
Original data and encoder weights are preserved. The ten targeted tests pass,
and every exported prediction, objective and score was independently recomputed.

The probe reports and CSVs also include fitting-selected constant and random
accuracy baselines. For holding, always **No** scores **53.15%**, fair-coin
guessing has expected accuracy **50.00%**, and training-frequency random guessing
has expected accuracy **50.19%**. For location, always predicting every type false
already scores **96.59% per-output accuracy** across all evaluation states;
exact-set accuracy and positive F1 give more useful context for the probes.
On evaluation states at a receptacle, the fitting-selected most frequent full
set, **fridge alone**, scores **9.30% exact-set accuracy**, versus **40.11–46.47%**
for the probes. Random scores are analytic expectations. Baseline choices use
only fitting labels, with matching fitting subsets for conditional evaluation;
the original probe scores, weights and trajectory split are preserved.

The [five-checkpoint training-dynamics study](results/alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_10_25_50/README.md)
compares frozen encoders at **0, 100, 300, 600 and 1,000 updates** for the same
SIGReg-10/25/50 runs. Step zero is reconstructed from seed 42 and the original
constructor, with the checked original initialization diagnostics reproduced
exactly; the three curves share that initialization and its fitted readouts.
RoBERTa remains pretrained/frozen; the probed observation head is random at step
zero. Saved 100/300/600 checkpoints get fresh probes with the original fixed
split and fitting recipe, while all 1,000-update results are reused exactly.
No world-model training or new episode collection is involved.

Across the five checkpoints, holding accuracy starts at **83.08%** and finishes
at **73.52% / 76.54% / 76.32%** for SIGReg 10/25/50. Location macro positive F1
at receptacles starts at **50.74%**, initially dips at update 100, and finishes
at **49.28% / 53.90% / 55.59%**. Weight 50 peaks at **56.25%** at update 600
among these five measured points. Thus the fixed-probe study shows stronger
location decodability with larger SIGReg weights, while holding is more
linearly accessible at initialization. These are variable-specific diagnostics
within the encoder's training corpus and do not measure control performance.
The figure uses effective training epochs (`processed windows / 18,042`),
with a second axis for optimizer updates; both exposure and the sampler's
281-update epoch count are retained in the CSV. Constant/random references,
all readout loss records and independent prediction/score verification are
published in the consolidated report; the earlier final-only export is preserved in the archive.

## Expanded Agent-G2 + AgentTraj-L training corpus

The preserved unchanged-command expansion contains **3,783 trajectories, 27,661 transitions and 20,095 K=3 windows**, adding 230 AgentTraj-L trajectories to the preserved Agent-G2 corpus. All episodes are from the original 3,553 training games. No model training was launched. [Dataset recipe, exclusions and verification](results/alfworld/text-jepa/agentg2_agenttraj_l_training_expansion/README.md). The active training path uses the placement-translation expansion below; earlier Agent-G2 sections describe the preserved original corpus.

## AgentTraj-L placement-translation expansion

The active dataset is now **5,567 trajectories, 53,212 transitions and 42,078 K=3 windows**. It reuses verified unchanged AgentTraj-L trajectories and adds separately labeled placement-command translations. Original corpora, checkpoints and historical reports are preserved. [Recipe, measured counts and verification](results/alfworld/text-jepa/agentg2_agenttraj_l_placement_translation_expansion/README.md).

## Expanded-corpus SIGReg-50 training comparison

Completed 1,000 updates on the expanded 42,078-window corpus with the original batch-64, LR-1e-3, unscaled-SIGReg-50, seed-42 recipe. Both runs process 64,000 windows. Final-100 mean prediction loss is 0.1840 versus 0.1688 originally; SIGReg discrepancy is similar and latent variance remains healthy. Distinct training-pool probes prevent a common-evaluation claim. [Loss curves, metrics, interpretation and verification](results/alfworld/text-jepa/original_vs_expanded_corpus_1000_updates_sigreg_50/README.md). Original experiment identities and checkpoints are preserved.

## Matched linear probes after corpus expansion

Completed linear holding and multi-label co-located-receptacle probes of the expanded SIGReg-50 encoder on the original 28,701 labeled states and fixed 80/20 game split, reusing original readouts for comparison. Holding accuracy increases **76.32% → 78.14%**; at-receptacle location macro F1 decreases **55.59% → 53.23%**. This is a variable-specific tradeoff within games seen during JEPA training, not an unseen-game evaluation. [Matched scores, readout convergence, recipe and verification](results/alfworld/text-jepa/linear_state_probes_original_vs_expanded_corpus_sigreg_50/README.md). No new encoder training or labels.

## Expanded-corpus checkpoint probe curve

Added expanded-corpus SIGReg-50 linear state probes at updates 0/100/300/600/1000 to the original SIGReg-10/25/50 figure in a separate experiment. Only updates 100/300/600 needed new fits; step-zero head equality and original initialization diagnostics were verified, and matched final probes were reused. The axes use common optimizer updates and processed windows; own-corpus effective passes remain in the CSV. [Four-curve checkpoint comparison](results/alfworld/text-jepa/linear_state_probes_original_and_expanded_corpus/README.md).

<!-- consolidated-state-probes -->

## Consolidated current-state and next-state probes

Final-checkpoint scores, current-state dynamics and frozen one-step next-state evaluation now share each configuration's original probe folder, with one CSV, README and comparison plot. The superseded separate exports are archived with source hashes. [Original SIGReg 10/25/50 comparison](results/alfworld/text-jepa/linear_state_probes_holding_receptacle_sigreg_10_25_50/README.md) · [Original and expanded corpus comparison](results/alfworld/text-jepa/linear_state_probes_original_and_expanded_corpus/README.md).

At 1,000 updates, predicted-next holding accuracy is **66.73% / 69.47% / 69.53%** for original SIGReg 10/25/50 and **73.43%** for expanded SIGReg 50. Predicted-next location exact-set accuracy is **38.24% / 43.10% / 45.20%** and **42.62%**, respectively. All use the same 5,044 held-out-probe transitions within the original training corpus, unchanged readouts/normalization, and a common fixed split. No new world-model training or probe fitting was performed for next-state evaluation. Independent NumPy predictor checks and rescoring passed at all checkpoints.
