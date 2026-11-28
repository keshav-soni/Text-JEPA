# BabyAI-Text provenance

## Current corpus: `babyai_multitask_v3` (no open)

See `collection_report.json`.

| Split | Episodes | Mix |
| --- | ---: | --- |
| `babyai_train.jsonl` | 3000 | goto/pickup/putnext ×1000, success-only |
| `babyai_val.jsonl` | 300 | ×100 each |
| `babyai_test.jsonl` | 500 | ~equal thirds |
| `babyai_failures.jsonl` | 500 | bot timeouts on harder levels |

**Open-door tasks are excluded.**

Each step stores engine-fact probes:

- `holding_correct_instance`
- `dist_to_target` / `dist_to_target_bin` ∈ `{1,2,3,>=4}` (d==0 → bin `1`)
- `target_name`, `target_positions`

Success envs: GoToLocal / PickupLocal / PutNextLocal.  
Failure envs: GoToObjMaze / Pickup / PutNext.

Failure rules: [FAILURE_DEFINITION.md](FAILURE_DEFINITION.md).

Archives:

- `archive_babyai_v1_putnext1000/`
- `archive_babyai_v2_with_open/`
