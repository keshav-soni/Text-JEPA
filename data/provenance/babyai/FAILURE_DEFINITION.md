# BabyAI failure corpus — frozen definition

Versioned with the optimized multi-task export. Changing this definition
requires a new corpus version string in `collection_report.json`.

## What counts as a failure episode

A trajectory is admitted to `babyai_failures.jsonl` **iff all** of:

1. **Same collector** as successes: `scripts/collect_babyai.py` → `rollout_episode`.
2. **Policy is BabyAI `Bot`** (`source.policy == "bot"`). Expert strategy tried
   the mission; we do **not** use `random`, and we do **not** hand-write failures.
3. **Rollout finished without collector/policy exception.** Bot `replan` crashes
   are `policy_errors` and are discarded — they are **not** failure samples.
4. **`success == false`**, with `termination` in:
   - `timeout` — reached `env.max_steps` without completing the mission
     (typical case: bot got stuck / ran out of steps);
   - `fail` — environment returned `done` with non-positive reward
     (mission ended unsuccessfully).
5. **`num_transitions >= 3`** (same floor as success admission).
6. **Identical schema and obs text** to success JSONL:
   - full `steps` with `obs` / `action` / `reward` / oracle fields;
   - BabyAI-Text description strings (not official image obs);
   - terminal row with `action=null`, `reward=0.0`.
7. **Level IDs** come from `collection.failure_task_envs` (harder mazes /
   non-Local rooms). Success splits keep easier Local envs. We do **not** fake
   timeouts by cutting `max_steps` only on easy Local levels.

## What is explicitly not a failure

| Case | Handling |
| --- | --- |
| Bot exception / replan crash | drop (`policy_errors`) |
| Random-policy episode | never collected into failures |
| Manually constructed / edited traj | forbidden |
| Successful bot demo | goes to train/val/test only |

## Why this standard

Downstream contrasts (success vs failure) only make sense if failures are
**natural unsuccessful expert attempts** under the same observation and action
format—not a different distribution invented by another policy or by hand.
