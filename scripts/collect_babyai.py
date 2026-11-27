"""Collect BabyAI-Text episodes into ALFWorld-compatible JSONL trajectories.

Schema (one episode per line), matching data/dataset.py / alfworld_train.jsonl:

{
  "trajectory_id": "...",
  "task_id": "...",
  "task_type": "...",
  "task_desc": "<mission>",
  "official_split": "train"|"test",
  "split": "train"|"test",
  "steps": [
    {"obs": "<text>", "action": "<text or null>", "reward": 0.0,
     "done": false, "success": false, "valid_action": true, "no_op": false,
     "holding": null|"red key", "facing": 0}
  ],
  "success": true,
  "termination": "success"|"timeout"|"fail",
  "episode_return": 0.0,
  "source": {"collector": "scripts/collect_babyai.py", "policy": "bot", ...}
}

Terminal convention (same idea as ALFWorld JSONL):
  - len(steps) == num_transitions + 1
  - steps[-1].action is null (final observation only; reward is 0.0 there)
  - Read success / return from episode-level fields, not steps[-1]
  - World-model code shifts steps[t].action -> steps[t+1].obs; there is no next_obs field

Failure corpus (frozen; see data/provenance/babyai/FAILURE_DEFINITION.md):
  - Only natural BabyAI Bot rollouts that end unsuccessful (timeout or done
    without reward). Same JSONL schema and BabyAI-Text obs as successes.
  - Not: bot exceptions, random policy, or hand-written trajectories.

Usage:
  source /path/to/babyai-venv/bin/activate && unset LD_LIBRARY_PATH
  python scripts/collect_babyai.py --pilot
  python scripts/collect_babyai.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from pathlib import Path
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/babyai.yaml"
MANIFEST_DIR = ROOT / "data/manifests/babyai"
PROVENANCE_DIR = ROOT / "data/provenance/babyai"

ACTION_NAMES = [
    "turn left",
    "turn right",
    "go forward",
    "pick up",
    "drop",
    "toggle",
    "done",
]

FACING_NAMES = {0: "right", 1: "down", 2: "left", 3: "up"}

# Frozen failure-admission policy. Keep in sync with configs/babyai.yaml
# collection.failure_definition and data/provenance/babyai/FAILURE_DEFINITION.md.
FAILURE_TERMINATIONS = frozenset({"timeout", "fail"})
FAILURE_MIN_TRANSITIONS = 3


def is_admitted_failure(episode: dict, *, policy_required: str = "bot") -> bool:
    """Return True iff episode matches the frozen failure definition."""
    if episode.get("_error"):
        return False
    source = episode.get("source") or {}
    if source.get("policy") != policy_required:
        return False
    if episode.get("success"):
        return False
    if episode.get("termination") not in FAILURE_TERMINATIONS:
        return False
    if int(episode.get("num_transitions") or 0) < FAILURE_MIN_TRANSITIONS:
        return False
    steps = episode.get("steps") or []
    if not steps or steps[-1].get("action") is not None:
        return False
    return True


def load_config(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def action_id_to_text(action_id: int, names: list[str] = ACTION_NAMES) -> str:
    if action_id < 0 or action_id >= len(names):
        raise ValueError(f"Unknown action id {action_id}")
    return names[action_id]


def _reset(env):
    result = env.reset()
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, {}


def _step(env, action: int):
    result = env.step(action)
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        done = bool(terminated or truncated)
        return observation, float(reward), done, info
    observation, reward, done, info = result
    return observation, float(reward), bool(done), info


def text_from_env(env, info: dict | None = None) -> str:
    descriptions = None
    if info and isinstance(info, dict):
        descriptions = info.get("descriptions")
    if not descriptions:
        unwrapped = env.unwrapped
        if not hasattr(unwrapped, "language"):
            unwrapped.language = "english"
        descriptions = unwrapped.gen_graph().get("descriptions", [])
    return ", ".join(descriptions) if descriptions else ""


def oracle_state(env) -> dict:
    unwrapped = env.unwrapped
    carrying = getattr(unwrapped, "carrying", None)
    facing = int(getattr(unwrapped, "agent_dir", -1))
    holding = None if carrying is None else f"{carrying.color} {carrying.type}"
    return {
        "holding": holding,
        "facing": facing,
        "facing_name": FACING_NAMES.get(facing),
        "agent_pos": [int(x) for x in getattr(unwrapped, "agent_pos", ())]
        if getattr(unwrapped, "agent_pos", None) is not None
        else None,
    }


def primary_target_desc(instrs):
    """Return BabyAI ObjDesc for the task's primary target (putnext uses A=desc_move)."""
    name = type(instrs).__name__
    if name == "GoToInstr":
        return instrs.desc, "goto"
    if name == "PickupInstr":
        return instrs.desc, "pickup"
    if name == "PutNextInstr":
        return instrs.desc_move, "putnext"
    return None, "other"


def target_positions(env, desc) -> list[list[int]]:
    """Read-only grid scan for objects matching ObjDesc.

    Do **not** call BabyAI `update_objs_poss` / `find_matching_objs` during
    rollouts: those mutate instruction bookkeeping and break Bot.replan.
    """
    unwrapped = env.unwrapped
    if desc is None:
        return []
    grid = unwrapped.grid
    out: list[list[int]] = []
    for x in range(grid.width):
        for y in range(grid.height):
            cell = grid.get(x, y)
            if cell is None:
                continue
            if desc.type is not None and cell.type != desc.type:
                continue
            if desc.color is not None and cell.color != desc.color:
                continue
            # Ignore doors for goto/pickup/putnext primary targets.
            if cell.type == "door":
                continue
            out.append([int(x), int(y)])
    return out


def carrying_matches_desc(carrying, desc) -> bool:
    if carrying is None or desc is None:
        return False
    color_ok = desc.color is None or carrying.color == desc.color
    type_ok = desc.type is None or carrying.type == desc.type
    return bool(color_ok and type_ok)


def dist_to_target_bin(distance: int | None) -> str | None:
    """Map manhattan distance to {1,2,3,>=4}; d==0 merges into bin 1."""
    if distance is None:
        return None
    if distance <= 1:
        return "1"
    if distance == 2:
        return "2"
    if distance == 3:
        return "3"
    return ">=4"


def oracle_probe_labels(env) -> dict:
    """Engine-fact probes: holding_correct_instance + dist_to_target_bin."""
    unwrapped = env.unwrapped
    instrs = getattr(unwrapped, "instrs", None)
    desc, kind = primary_target_desc(instrs) if instrs is not None else (None, "other")
    carrying = getattr(unwrapped, "carrying", None)
    holding_correct = carrying_matches_desc(carrying, desc)
    agent = getattr(unwrapped, "agent_pos", None)
    positions = target_positions(env, desc)
    target_color = getattr(desc, "color", None) if desc is not None else None
    target_type = getattr(desc, "type", None) if desc is not None else None
    target_name = (
        None
        if target_type is None
        else (
            f"{target_color} {target_type}"
            if target_color is not None
            else str(target_type)
        )
    )

    if holding_correct:
        distance = 0
    elif agent is None or not positions:
        distance = None
    else:
        ax, ay = int(agent[0]), int(agent[1])
        distance = min(abs(ax - x) + abs(ay - y) for x, y in positions)

    return {
        "target_name": target_name,
        "target_kind": kind,
        "target_positions": positions,
        "holding_correct_instance": bool(holding_correct),
        "dist_to_target": distance,
        "dist_to_target_bin": dist_to_target_bin(distance),
    }


def mission_task_type(mission: str) -> str:
    text = (mission or "").lower()
    if "then" in text or "after" in text:
        return "seq"
    if text.startswith("put ") or " next to " in text:
        return "putnext"
    if text.startswith("open "):
        return "open"
    if text.startswith("pick up") or text.startswith("pickup"):
        return "pickup"
    if text.startswith("go to") or text.startswith("goto"):
        return "goto"
    return "other"


def make_env(env_id: str):
    import gym
    import babyai_text  # noqa: F401

    env = gym.make(env_id)
    unwrapped = env.unwrapped
    if not hasattr(unwrapped, "language"):
        unwrapped.language = "english"
    return env


def choose_action(policy: str, env, bot, previous_action, rng) -> int:
    if policy == "bot":
        action = bot.replan(previous_action)
        return int(action)
    if policy == "random":
        return int(env.action_space.sample())
    raise ValueError(f"Unknown policy: {policy}")


def seed_env(env, seed: int) -> None:
    unwrapped = env.unwrapped
    if hasattr(unwrapped, "seed"):
        unwrapped.seed(seed)
    elif hasattr(env, "seed"):
        env.seed(seed)


def rollout_episode(env, *, seed: int, policy: str, max_steps: int, split: str, env_id: str) -> dict | None:
    """Roll out one episode. Returns None if the bot/policy raises."""
    seed_env(env, seed)
    observation, info = _reset(env)
    unwrapped = env.unwrapped
    mission = str(getattr(unwrapped, "mission", "") or "")
    bot = None
    if policy == "bot":
        from babyai.bot import Bot

        bot = Bot(unwrapped)

    steps = []
    previous_action = None
    last_reward = 0.0
    done = False
    success = False
    termination = "timeout"

    # Reject open / unsupported instruction classes early.
    task_type_preview = mission_task_type(mission)
    if task_type_preview not in {"goto", "pickup", "putnext"}:
        return {
            "_error": f"unsupported_task_type:{task_type_preview}",
            "seed": seed,
            "mission": mission,
        }

    try:
        for _ in range(max_steps):
            state = oracle_state(env)
            probes = oracle_probe_labels(env)
            obs_text = text_from_env(env, info)
            action_id = choose_action(policy, env, bot, previous_action, None)
            action_text = action_id_to_text(action_id)
            observation, reward, done, info = _step(env, action_id)
            last_reward = reward
            # BabyAI sparse success: positive reward on completion.
            step_success = bool(done and reward > 0)
            steps.append(
                {
                    "obs": obs_text,
                    "action": action_text,
                    "source_action": action_text,
                    "reward": float(reward),
                    "done": bool(done),
                    "success": step_success,
                    "valid_action": True,
                    "no_op": False,
                    "holding": state["holding"],
                    "facing": state["facing"],
                    "facing_name": state["facing_name"],
                    "agent_pos": state["agent_pos"],
                    **probes,
                }
            )
            previous_action = action_id
            if done:
                success = step_success
                termination = "success" if success else "fail"
                break
    except Exception:
        return {
            "_error": traceback.format_exc(),
            "seed": seed,
            "mission": mission,
        }

    # Terminal observation with action=None (ALFWorld convention).
    # Reward stays on the transition that caused done; the terminal row is
    # observation-only so sum(step.reward) matches episode_return.
    if steps:
        final_state = oracle_state(env)
        final_probes = oracle_probe_labels(env)
        steps.append(
            {
                "obs": text_from_env(env, info),
                "action": None,
                "source_action": None,
                "reward": 0.0,
                "done": None,
                "success": None,
                "valid_action": None,
                "no_op": None,
                "holding": final_state["holding"],
                "facing": final_state["facing"],
                "facing_name": final_state["facing_name"],
                "agent_pos": final_state["agent_pos"],
                **final_probes,
            }
        )

    task_type = mission_task_type(mission)
    task_id = f"{env_id}/{split}/seed_{seed}"
    payload = json.dumps(
        {"task_id": task_id, "mission": mission, "seed": seed, "steps": len(steps)},
        sort_keys=True,
    )
    trajectory_id = hashlib.sha256(payload.encode()).hexdigest()
    transitions = sum(1 for step in steps if step.get("action") is not None)
    return {
        "trajectory_id": trajectory_id,
        "task_id": task_id,
        "task_type": task_type,
        "task_desc": mission,
        "official_split": split,
        "split": split,
        "steps": steps,
        "success": bool(success),
        "termination": termination,
        "source": {
            "collector": "scripts/collect_babyai.py",
            "policy": policy,
            "env_id": env_id,
            "seed": seed,
        },
        "num_transitions": transitions,
        "no_op_transitions": 0,
        "episode_return": float(last_reward),
    }


def write_jsonl(path: Path, episodes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode, ensure_ascii=False) + "\n")


def write_manifest(split: str, episodes: list[dict], *, envs: dict | str) -> Path:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    path = MANIFEST_DIR / f"{split}.json"
    type_counts: dict[str, int] = {}
    for ep in episodes:
        type_counts[ep["task_type"]] = type_counts.get(ep["task_type"], 0) + 1
    payload = {
        "split": split,
        "envs": envs,
        "task_type_counts": type_counts,
        "episodes": [
            {
                "task_id": ep["task_id"],
                "task_type": ep["task_type"],
                "trajectory_id": ep["trajectory_id"],
                "success": ep["success"],
                "termination": ep.get("termination"),
                "env_id": (ep.get("source") or {}).get("env_id"),
                "num_transitions": ep["num_transitions"],
            }
            for ep in episodes
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def allocate_quotas(total: int, task_types: list[str]) -> dict[str, int]:
    if total <= 0 or not task_types:
        return {t: 0 for t in task_types}
    base, rem = divmod(total, len(task_types))
    quotas = {t: base for t in task_types}
    for t in task_types[:rem]:
        quotas[t] += 1
    return quotas


def collect_quota(
    env,
    *,
    split: str,
    env_id: str,
    expected_task_type: str,
    policy: str,
    max_steps: int,
    target_count: int,
    start_seed: int,
    admit_success: bool,
    admit_failure: bool,
    max_attempts: int | None = None,
    attempts_multiplier: int = 40,
) -> tuple[list[dict], dict]:
    """Collect up to target_count episodes under success and/or failure gates."""
    episodes: list[dict] = []
    attempts = 0
    errors = 0
    skipped_success = 0
    skipped_failure = 0
    skipped_type = 0
    skipped_short = 0
    seed = start_seed
    limit = (
        max_attempts
        if max_attempts is not None
        else max(target_count * attempts_multiplier, target_count + 100)
    )
    while len(episodes) < target_count and attempts < limit:
        attempts += 1
        episode = rollout_episode(
            env,
            seed=seed,
            policy=policy,
            max_steps=max_steps,
            split=split,
            env_id=env_id,
        )
        seed += 1
        if episode is None:
            continue
        if "_error" in episode:
            errors += 1
            continue
        if episode["task_type"] != expected_task_type:
            skipped_type += 1
            continue
        if episode["num_transitions"] < FAILURE_MIN_TRANSITIONS:
            skipped_short += 1
            continue
        if episode["success"]:
            if not admit_success:
                skipped_success += 1
                continue
        else:
            if not (admit_failure and is_admitted_failure(episode, policy_required=policy)):
                skipped_failure += 1
                continue
        episodes.append(episode)
        if len(episodes) % 50 == 0 or len(episodes) == target_count:
            print(
                json.dumps(
                    {
                        "progress": True,
                        "split": split,
                        "task_type": expected_task_type,
                        "collected": len(episodes),
                        "target": target_count,
                        "attempts": attempts,
                    }
                ),
                flush=True,
            )
    stats = {
        "split": split,
        "task_type": expected_task_type,
        "env_id": env_id,
        "target": target_count,
        "collected": len(episodes),
        "attempts": attempts,
        "policy_errors": errors,
        "skipped_wrong_type": skipped_type,
        "skipped_short": skipped_short,
        "skipped_success_when_unwanted": skipped_success,
        "skipped_non_admitted_failure": skipped_failure,
        "seed_start": start_seed,
        "seed_end": seed - 1,
    }
    return episodes, stats


def collect_balanced(
    task_envs: dict[str, str],
    *,
    split: str,
    policy: str,
    max_steps: int,
    total: int,
    start_seed: int,
    admit_success: bool,
    admit_failure: bool,
    attempts_multiplier: int = 40,
) -> tuple[list[dict], dict]:
    task_types = list(task_envs.keys())
    quotas = allocate_quotas(total, task_types)
    episodes: list[dict] = []
    per_task = {}
    seed = start_seed
    for task_type, env_id in task_envs.items():
        env = make_env(env_id)
        try:
            got, stats = collect_quota(
                env,
                split=split,
                env_id=env_id,
                expected_task_type=task_type,
                policy=policy,
                max_steps=max_steps,
                target_count=quotas[task_type],
                start_seed=seed,
                admit_success=admit_success,
                admit_failure=admit_failure,
                attempts_multiplier=attempts_multiplier,
            )
        finally:
            env.close()
        episodes.extend(got)
        per_task[task_type] = stats
        seed = stats["seed_end"] + 1
    summary = {
        "split": split,
        "target": total,
        "collected": len(episodes),
        "quotas": quotas,
        "task_envs": task_envs,
        "task_type_counts": {
            t: sum(1 for ep in episodes if ep["task_type"] == t) for t in task_types
        },
        "per_task": per_task,
        "seed_start": start_seed,
        "seed_end": seed - 1,
    }
    return episodes, summary


def collect_episodes(config: dict, *, pilot: bool = False) -> dict:
    env_cfg = config["env"]
    col = config["collection"]
    policy = col.get("policy", "bot")
    if policy != "bot":
        raise SystemExit("Optimized corpus requires policy=bot (failure definition is bot-only)")
    max_steps = int(env_cfg.get("max_steps", 64))
    base_seed = int(env_cfg.get("seed", 42))
    task_envs = col.get("task_envs") or {"mixed": env_cfg["id"]}
    failure_task_envs = col.get("failure_task_envs") or task_envs
    fail_attempts_mult = int(
        (col.get("failure_definition") or {}).get("max_attempts_multiplier", 80)
    )

    n_train = int(col.get("num_train_episodes", 3000))
    n_val = int(col.get("num_val_episodes", 300))
    n_test = int(col.get("num_test_episodes", 500))
    n_fail = int(col.get("num_failure_episodes", 500))
    if pilot:
        n_train, n_val, n_test, n_fail = 8, 4, 4, 8

    train_path = ROOT / col["output_train"]
    val_path = ROOT / col.get("output_val", "data/trajectories/babyai_val.jsonl")
    test_path = ROOT / col["output_test"]
    fail_path = ROOT / col.get("output_failures", "data/trajectories/babyai_failures.jsonl")
    if pilot:
        train_path = ROOT / "data/trajectories/babyai_pilot_train.jsonl"
        val_path = ROOT / "data/trajectories/babyai_pilot_val.jsonl"
        test_path = ROOT / "data/trajectories/babyai_pilot_test.jsonl"
        fail_path = ROOT / "data/trajectories/babyai_pilot_failures.jsonl"

    started = time.time()
    train_eps, train_stats = collect_balanced(
        task_envs,
        split="train",
        policy=policy,
        max_steps=max_steps,
        total=n_train,
        start_seed=base_seed,
        admit_success=True,
        admit_failure=False,
    )
    val_eps, val_stats = collect_balanced(
        task_envs,
        split="val",
        policy=policy,
        max_steps=max_steps,
        total=n_val,
        start_seed=base_seed + 200_000,
        admit_success=True,
        admit_failure=False,
    )
    test_eps, test_stats = collect_balanced(
        task_envs,
        split="test",
        policy=policy,
        max_steps=max_steps,
        total=n_test,
        start_seed=base_seed + 100_000,
        admit_success=True,
        admit_failure=False,
    )
    fail_eps, fail_stats = collect_balanced(
        failure_task_envs,
        split="failures",
        policy=policy,
        max_steps=max_steps,
        total=n_fail,
        start_seed=base_seed + 300_000,
        admit_success=False,
        admit_failure=True,
        attempts_multiplier=fail_attempts_mult,
    )

    write_jsonl(train_path, train_eps)
    write_jsonl(val_path, val_eps)
    write_jsonl(test_path, test_eps)
    write_jsonl(fail_path, fail_eps)
    write_manifest("train", train_eps, envs=task_envs)
    write_manifest("val", val_eps, envs=task_envs)
    write_manifest("test", test_eps, envs=task_envs)
    write_manifest("failures", fail_eps, envs=task_envs)

    report = {
        "corpus_version": "babyai_multitask_v2",
        "policy": policy,
        "max_steps": max_steps,
        "pilot": pilot,
        "task_envs": task_envs,
        "failure_task_envs": failure_task_envs,
        "failure_definition": col.get("failure_definition"),
        "seconds": round(time.time() - started, 2),
        "train": train_stats,
        "val": val_stats,
        "test": test_stats,
        "failures": fail_stats,
        "outputs": {
            "train_jsonl": str(train_path.relative_to(ROOT)),
            "val_jsonl": str(val_path.relative_to(ROOT)),
            "test_jsonl": str(test_path.relative_to(ROOT)),
            "failures_jsonl": str(fail_path.relative_to(ROOT)),
            "train_manifest": "data/manifests/babyai/train.json",
            "val_manifest": "data/manifests/babyai/val.json",
            "test_manifest": "data/manifests/babyai/test.json",
            "failures_manifest": "data/manifests/babyai/failures.json",
            "failure_definition": "data/provenance/babyai/FAILURE_DEFINITION.md",
        },
    }
    PROVENANCE_DIR.mkdir(parents=True, exist_ok=True)
    report_name = "collection_report_pilot.json" if pilot else "collection_report.json"
    (PROVENANCE_DIR / report_name).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned collection config without rolling out",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Collect a tiny multitask corpus into babyai_pilot_*.jsonl",
    )
    parser.add_argument("--num-train", type=int, default=None)
    parser.add_argument("--num-val", type=int, default=None)
    parser.add_argument("--num-test", type=int, default=None)
    parser.add_argument("--num-failures", type=int, default=None)
    parser.add_argument("--policy", choices=["bot", "random"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)

    if args.num_train is not None:
        config["collection"]["num_train_episodes"] = args.num_train
    if args.num_val is not None:
        config["collection"]["num_val_episodes"] = args.num_val
    if args.num_test is not None:
        config["collection"]["num_test_episodes"] = args.num_test
    if args.num_failures is not None:
        config["collection"]["num_failure_episodes"] = args.num_failures
    if args.policy is not None:
        config["collection"]["policy"] = args.policy
    if args.seed is not None:
        config["env"]["seed"] = args.seed

    if args.dry_run:
        print(json.dumps(config, indent=2))
        return

    report = collect_episodes(config, pilot=args.pilot)
    print(json.dumps(report, indent=2))
    if report["train"]["collected"] == 0:
        raise SystemExit("Collected 0 train episodes")
    if (not args.pilot) and report["failures"]["collected"] == 0:
        raise SystemExit("Collected 0 failure episodes; check failure_definition / envs")


if __name__ == "__main__":
    main()
