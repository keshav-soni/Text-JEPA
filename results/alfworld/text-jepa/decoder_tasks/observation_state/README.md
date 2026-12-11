# ALFWorld observation and state-QA projector

Figure 2 uses a freshly initialized projection with frozen ModernBERT, latent dynamics and Qwen3-4B. Each of 3,000 AdamW updates uses 32 observed-state reconstruction targets and 32 state questions. Reconstruction shuffles complete passes before repeating frames. State questions sample agent location, holding, previous command validity and object location uniformly. The optimizer warms up for 100 updates to 0.001 and decays to 0.00001. Seed 42. Only observation and state-QA answers supervise the projection.

The bundle includes training and evaluation code in `source/`, trajectories, state questions, encoded histories, model snapshots, frozen dynamics and their hashes in `inputs/`, and the resulting adapter and training diagnostics in `training/`. Large machine-local input files are materialized as ordinary files sharing disk blocks with the original assets. An existing bundle can train and evaluate offline in the project training environment. For a fresh repository checkout, `python3 prepare_inputs.py` stages the inputs from the repository's active dataset, model cache and frozen WM run.

From the Text-JEPA repository:

```bash
source env-train.sh
cd results/alfworld/text-jepa/decoder_tasks/observation_state
bash train.sh
bash evaluate.sh
python render_figure.py
```

To repeat training from initialization with an existing checkpoint, copy the bundle to a new directory excluding the training outputs before running the commands. The trainer resumes if a checkpoint is present. Evaluation uses all 140 official valid_seen games, greedy decoding, 387 observation tokens and 192 QA tokens. Figure 2 covers horizons 0–7 for the encoded endpoint, action-conditioned latent rollout, and persistent starting state. Horizon zero scores the observed state.

Run `python verify.py` to verify input and checkpoint hashes, the trainer version, draw counts and coverage against independently enumerated evaluation windows. The 96,000 reconstruction draws cover all 52,773 training frames.
