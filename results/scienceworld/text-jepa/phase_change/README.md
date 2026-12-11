# ScienceWorld phase-change world model and probes

The experiment covers six ScienceWorld tasks. Four ask the agent to boil, melt, freeze, or change the state of a substance. Two ask for the melting point of a known or unknown substance. The agent starts with an orange. The holding label is positive whenever its inventory lists any other item, and the room label is the room name from the simulator's look response.

The [LLM decoder experiment](decoder/README.md) uses this world model and episode split for observation reconstruction, room, carried items, thermometer readings, and inverse actions.

## Held-out results

The table gives test accuracy for the final checkpoint. The directly encoded current state at horizon zero gives 89.0% room accuracy and 100.0% holding accuracy over 4,640 frames.

| Steps ahead | Target | Eligible windows | Persistence | WM forecast | Encoded endpoint |
|---:|---|---:|---:|---:|---:|
| 1 | Room | 4,546 | 84.7% | 88.5% | 88.8% |
| 1 | Holding | 4,546 | 97.9% | 100.0% | 100.0% |
| 3 | Room | 4,358 | 77.9% | 88.5% | 88.4% |
| 3 | Holding | 4,358 | 93.7% | 100.0% | 100.0% |
| 5 | Room | 4,170 | 75.7% | 88.8% | 87.9% |
| 5 | Holding | 4,170 | 90.0% | 100.0% | 100.0% |
| 10 | Room | 3,700 | 68.5% | 86.4% | 86.4% |
| 10 | Holding | 3,700 | 87.2% | 100.0% | 100.0% |

When the room changes over three actions, accuracy is 62.7% for the forecast, 8.5% for persistence, and 61.2% for the encoded endpoint (930 windows). Across all three-step endpoints, 79.2% are in the kitchen. Room macro F1 across the ten rooms is 0.276 for the forecast, 0.154 for persistence, and 0.283 for the encoded endpoint. All reported results use one training seed.

The holding forecast gets all 4,358 three-step endpoints correct, including 197 negatives and all 275 changed windows. In every test episode the only change to this binary label follows the command `pick up thermometer`, and it stays positive thereafter. This corpus therefore tests one acquisition pattern. [All test metrics](test_metrics.json)

![Test probe accuracy versus rollout horizon, for all windows and for changed-label windows](test_rollouts.png)

## Trajectories

| Official split | Successful episodes | Distinct task variations | Observed states | Three-action windows |
|---|---:|---:|---:|---:|
| Train | 1,056 | 410 | 40,920 | 37,752 |
| Dev | 85 | 85 | 4,508 | 4,253 |
| Test | 94 | 94 | 4,640 | 4,358 |

Each episode comes from resetting a variation and executing the simulator's own gold commands with default physics. Admission requires a terminal score of 100 and at least three actions. The collector draws from each official variation split in seeded shuffled order. Extra passes over training variations obtain additional expert paths. It discards duplicate complete observation/action traces across all splits. All six tasks appear in every split. The task mix follows the available variations and expert paths. The two melting-point tasks account for 845 training episodes and 82 test episodes.

The ALFWorld frozen-mean run trained on 37,737 overlapping three-action windows. ScienceWorld has 34,884 distinct full prefixes ending a training window. Each test window has a unique full prefix, and zero of the test forecasts repeat a complete training start history and three-command sequence. The collector's seed controls variation order. The saved trajectories fix the exact replays for replication. [Collection manifest, counts, and hashes](../../../../data/scienceworld_phase/collection.json)

## Training and evaluation

The WM predicts the 768-dimensional masked mean of frozen ModernBERT-base observation histories. The action head and residual predictor learn from three equally weighted latent MSE losses. Training starts from seed 42 and uses 6,000 AdamW updates, batch 64, peak LR 0.001, 600 warmup updates, cosine decay and no SIGReg. The observation context is 8,192 tokens including special tokens. Training processed 384,000 window draws. On the fixed 64-window training diagnostic panel, the final summed three-step latent MSE was 0.0003884 for the WM and 0.0182168 for persistence. [Training summary](wm_training.json) [ALFWorld reference](../../../alfworld/text-jepa/frozen_modernbert/README.md)

Separate affine probes fit the room and holding labels from all observed training states using train-only standardization and the ALFWorld L2-regularized sigmoid fitting routine. The room probe selects the highest-scoring room. The holding probe thresholds a single logit at zero. Both probes remain fixed throughout test evaluation. At horizon zero the probe reads the observed current state. At each later horizon the forecast uses only the start vector and recorded commands. Persistence reads the start vector, and the encoded-endpoint control reads the history up to the actual endpoint. All three score against the same endpoint labels on the same windows. The changed subset requires different start and end labels for the target under evaluation.

## Reproduce

From the repository root, activate the training environment, install the pinned ScienceWorld dependencies, and set the local backbone path. The commands below assume a fresh run directory. The saved JSONLs can be used directly to repeat model training.

```bash
source env-train.sh
python -m pip install -r requirements-scienceworld.txt
export TEXT_JEPA_BACKBONE="$PWD/.cache/runtime/hf-home/hub/models--answerdotai--ModernBERT-base/snapshots/8949b909ec900327062f0ebf497f51aef5e6f0c8"
phase_run=runs/scienceworld_phase_reproduction/wm
python scripts/prepare_portable_training.py scienceworld --data-root data/scienceworld_phase --run-dir "$phase_run"
python -u "$phase_run/source/scripts/train_updates.py" --run-dir "$phase_run" --max-seconds 2147483647
python -u "$phase_run/source/scripts/probe_scienceworld.py" --run-dir "$phase_run" \
  --checkpoint "$phase_run/checkpoints/step_006000.pt" --split test --max-horizon 10 \
  --batch-size 12 --out runs/scienceworld_phase_reproduction/test_probes
```

To recollect expert trajectories into a new directory, run the following with Java on the path. The collector keeps each replay under the supplied cache for restart.

```bash
JAVA_TOOL_OPTIONS='-Xmx1600m -XX:ActiveProcessorCount=1 -XX:+UseSerialGC' \
  python scripts/collect_scienceworld_phase.py --out runs/scienceworld_phase_recollection/data \
  --cache runs/scienceworld_phase_recollection/replays --workers 6
```
