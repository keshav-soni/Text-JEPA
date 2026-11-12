# AgentTraj-L and AgentInstruct trajectory audit

Static source-admission and overlap audit, completed November 11, 2026. **2,156 AgentTraj-L trajectories are new candidates for environment replay. No trajectories were replayed or added to training.** The production Agent-G2 corpus remains unchanged: 3,553 successful trajectories, 25,148 transitions and 18,042 three-step windows. This is a data audit, with no model training, evaluation scores or convergence losses.

| Audit outcome | AgentTraj-L | AgentInstruct |
| --- | ---: | ---: |
| Source records | 2,420 | 336 |
| Explicit full IDs in our verified training manifest | 2,181 | 0 |
| Explicit IDs in either official validation manifest | 0 | 0 |
| Explicit IDs absent from our manifests and pinned game archive | 239 | 0 |
| Records without a full game/trial ID | 0 | 336 |
| Action sequences parsed completely | 2,418 | 336 |
| Records with malformed action envelopes | 2 | 0 |
| Exact training-game/action matches to Agent-G2 | 23 | Unresolved game identity |
| Distinct new candidates with explicit training IDs | **2,156** | **0 admitted** |
| Actions in new candidates | 28,828 | — |
| Projected K=3 windows in new candidates | **24,516** | — |
| Replay-verified / added to training | 0 / 0 | 0 / 0 |

The AgentTraj-L counts partition exactly: 2,420 = 239 unknown IDs + 2 malformed records + 23 existing trajectories + 2,156 new candidates. There are no repeated training-game/action sequences within its parsed records. All 2,156 candidates have initial observations matching their declared training games after presentation-wrapper and whitespace normalization. They span 2,156 already-covered games; they add paths, not new official games.

If every candidate replays successfully at its full source length, the combined corpus would contain 5,709 trajectories and 42,558 three-step windows, approximately **2.36 times** the current window count. These are projections: replay may fail, terminate early, expose duplicates after terminal trimming, or reveal source/environment incompatibility. They are not measured additions, unique transition counts, or unique model-input windows.

## AgentInstruct identity and overlap

The release stores generic IDs `alfworld_0` through `alfworld_335`, with no full game/trial ID. Initial observation plus goal matches exactly one current training game for 135 records, two games for 159, and three games for 42. These are hints within the current training corpus; they do not prove identity or exclude a matching validation environment.

Ninety AgentInstruct records match a full AgentTraj-L training conversation after removing presentation wrappers, extracting explicit actions, and normalizing observation whitespace. Ninety-two match an AgentTraj-L training record's initial observation plus action sequence; three match those fields in Agent-G2. These are overlapping diagnostic counts, not disjoint additions. Generic IDs prevent an independent game-level overlap determination. All 336 remain outside the admissible candidate list. Recover original game IDs or establish identity and split membership through a separately documented replay audit before admission; do not infer provenance from a unique training-only initial-observation match.

## Source pins and extraction

- [AgentGym/AgentTraj-L](https://huggingface.co/datasets/AgentGym/AgentTraj-L/tree/cb518f5359f0b635a6b8c0c5cbf0469939a927c7), revision `cb518f5359f0b635a6b8c0c5cbf0469939a927c7`, `alfworld_train.json`, SHA-256 `423a6316906b56359d350cded873bf55b7642881056f830beb4b649e4243e52f`.
- [zai-org/AgentInstruct](https://huggingface.co/datasets/zai-org/AgentInstruct/tree/e252cf78ced8a0ea5f62cfd591784cdbbddbac8a), revision `e252cf78ced8a0ea5f62cfd591784cdbbddbac8a`, `data/alfworld-00000-of-00001-302ad687bb3817a4.parquet`, SHA-256 `d272314940a75333b65885cb9f6e7427340f63ddb15adf2242b2f82bf32c1dd6`.

Extract one explicit `Action:` / `ACTION:` command per assistant environment turn, excluding the initial acknowledgement and all reasoning. Strip surrounding command whitespace only; do not alias, repair, lowercase or otherwise rewrite commands. Reject missing/multiple action envelopes or multiline extracted commands. Preserve original records in the downloaded source. AgentTraj-L malformed rows are zero-based indices 805 and 1095. Case/indentation differences in otherwise explicit action envelopes are supported.

Admission requires the exact full game/trial ID in our checksum-verified official training manifest. Compare `(game ID, stripped action sequence)` against both the original pinned Agent-G2 sequences and their executed, terminal-trimmed sequences. Never admit unknown or validation IDs. Do not use source reasoning as state input. All 2,756 source conversations end on an assistant action and omit its final environment response; source files alone cannot provide complete training episodes or establish environment success. Parsed lengths are 3–39 actions (median 11) for AgentTraj-L and 3–35 (median 10) for AgentInstruct. No new data split was created.

## Artifacts and verification

- [Source-level metrics](metrics.csv).
- [Detailed audit/provenance](../../../archive/alfworld/text-jepa/public_trajectory_source_audit/audit.json), [per-record ledger](../../../archive/alfworld/text-jepa/public_trajectory_source_audit/trajectories.csv), [malformed records](../../../archive/alfworld/text-jepa/public_trajectory_source_audit/parse_issues.json), and [verification](../../../archive/alfworld/text-jepa/public_trajectory_source_audit/verification.json).
- [Original work audit, frozen script and candidate sequences](/work/hdd/bgzj/skumar4/text-jepa/datasets/public_trajectory_audit/audits/agenttraj_l_agentinstruct_training_admission). `replay_candidates.jsonl` is an action-only staging artifact, not a training export.
- [Pinned raw downloads](/work/hdd/bgzj/skumar4/text-jepa/datasets/public_trajectory_audit), [production corpus](/work/hdd/bgzj/skumar4/text-jepa/datasets/agentg2/b7df19d08971/alfworld_train.jsonl), and [audit implementation](/projects/bgzj/Text-JEPA/scripts/audit_public_trajectories.py).

Independent verification reconstructs commands using a separate line-based parser and checks every source record, candidate, exact baseline overlap, training-ID allowlist, source hashes, CSV/report agreement and unchanged production-corpus hash. Environment validity, actual terminal length and success remain unverified. No loss curves are produced for this static audit.

Reproduce from the pinned cached sources using the ALFWorld runtime and isolated `pyarrow==18.1.0` dependency (choose a fresh audit output directory):

```bash
PYTHONPATH=/work/hdd/bgzj/skumar4/text-jepa/datasets/public_trajectory_audit/dependencies \
  /projects/bgzj/Text-JEPA/.venv/bin/python -B \
  /projects/bgzj/Text-JEPA/scripts/audit_public_trajectories.py \
  --output /path/to/new/audit_directory
```

The recommended next collection stage is replay of the 2,156 explicit-ID AgentTraj-L candidates in the real environment, retaining genuine no-ops and exporting only environment-verified successful episodes under a new dataset identity. Preserve the existing corpus and official validation isolation.

## Completed follow-on collection

The subsequent [unchanged-command replay](../agentg2_agenttraj_l_training_expansion/README.md) added 230 trajectories. After explicit user authorization, the separate [placement-translation expansion](../agentg2_agenttraj_l_placement_translation_expansion/README.md) added another 1,784. Translation exposed 142 exact full-sequence duplicates, which were excluded. The active corpus contains 5,567 trajectories, 53,212 transitions and 42,078 K=3 windows; original audit counts above retain their static-audit scope and run identity.
