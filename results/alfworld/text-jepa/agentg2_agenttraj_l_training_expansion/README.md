# Agent-G2 + AgentTraj-L training corpus expansion

Completed replay, independent verification and corpus export. **Added 230 successful, distinct AgentTraj-L trajectories**, yielding **3,783 trajectories**, **27,661 environment transitions** and **20,095 K=3 windows** across the same **3,553 official training games**. This is data preparation, with no model training or held-out evaluation scores. Seed 42, ALFWorld 0.4.2 / TextWorld 1.7.0; full training-episode isolation, no held-out split.

![Verified corpus counts](dataset_comparison.png)

[Recorded corpus metrics](metrics.csv). Counts include real environment no-ops. Window counts are overlapping trajectory windows, not distinct physical transitions or guaranteed unique tokenized model inputs. No loss/convergence curve applies to this dataset collection.

## Recipe and exclusions

Replay the 2,156 explicit training-ID candidates from the [completed source audit](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/public_trajectory_source_audit/README.md). Pinned AgentTraj-L revision `cb518f5359f0b635a6b8c0c5cbf0469939a927c7`, file `alfworld_train.json`, SHA-256 `423a6316906b56359d350cded873bf55b7642881056f830beb4b649e4243e52f`. Remove the explicit action envelope and surrounding command whitespace only; no aliases, repairs or expert policy. Reset and step the real environment, seed 42; stop at actual termination. Preserve genuine invalid-action no-ops and final observations. Source reasoning and source-supplied observations do not enter training records. A five-per-task-type pilot precedes full replay; journal records support resumption.

The source audit already excluded 239 unknown game IDs, two malformed action sequences and 23 exact Agent-G2 matches. Of the 2,156 replay candidates, **230 won** and **1,926 failed to win**; failed episodes are preserved separately and excluded. Deduplication after terminal trimming removed **0 successful replays** whose executed game/action sequences were already present. Only the remaining **230** were added. AgentInstruct remains excluded pending full game/trial identification. Both official validation manifests remain excluded.

The original Agent-G2 file and all its records remain byte-for-byte unchanged. The combined file begins with those exact bytes, followed by the new records. This unchanged-command corpus is preserved as a separate dataset identity; the active project link now uses the separately published placement-translation expansion. Existing checkpoints, historical results and scripts pinned to the original work corpus retain their original dataset identity; no training was launched. Original windows: 18,042; combined windows: 20,095, a 1.114× increase. Longer action histories may truncate more often under the unchanged 510-token history budget; this collection does not establish a generalization benefit.

## Verification and provenance

All 2,156 journal/export records are checked for source commands, provenance, training membership, game hashes, exact terminal alignment, validity/no-op signals and report counts. Independent source command extraction uses a separate line-based parser. Upstream Gym observation/action/reward/done/success spot checks cover 6 trajectories and 71 transitions, covering 4 successful task types and available failure/no-op examples. The merged corpus is independently recounted, every executed game/action sequence is unique, and baseline bytes/hashes are preserved.

- [Combined training corpus](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2_agenttraj_l_training_expansion/alfworld_train.jsonl), [added AgentTraj-L episodes](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2_agenttraj_l_training_expansion/added_agenttraj_l.jsonl), [all successful replays](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2_agenttraj_l_training_expansion/successful_replays.jsonl), [excluded failures](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2_agenttraj_l_training_expansion/failed_replays.jsonl).
- [Original Agent-G2 corpus](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2/b7df19d08971/alfworld_train.jsonl); [frozen source, logs, replay journal and launch/monitor records](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2_agenttraj_l_training_expansion).
- [Replay verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/agentg2_agenttraj_l_training_expansion/replay_verification.json), [replay report](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/agentg2_agenttraj_l_training_expansion/replay_report.json), [merge report](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/agentg2_agenttraj_l_training_expansion/merge_report.json), [provenance](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/agentg2_agenttraj_l_training_expansion/provenance.json), [publication verification](/projects/bgzj/Text-JEPA/results/archive/alfworld/text-jepa/agentg2_agenttraj_l_training_expansion/publication_verified.json).

Reproduce using the frozen commands in [run.json](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2_agenttraj_l_training_expansion/run.json); do not overwrite this dataset identity with another source collection. No commits or pushes were made.

The unchanged-command replay exposed a placement dialect mismatch: many source commands use `put OBJECT in/on RECEPTACLE`, whereas our compiled games require `move OBJECT to RECEPTACLE`. No translation was applied in this experiment. The user subsequently authorized a separately versioned translated replay; its report will preserve this experiment identity.

[Completed placement-translation expansion](../agentg2_agenttraj_l_placement_translation_expansion/README.md): 1,784 translated trajectories added alongside these 230 unchanged trajectories; 5,567 total trajectories and 42,078 K=3 windows.
