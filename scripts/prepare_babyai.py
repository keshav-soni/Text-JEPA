"""Prepare BabyAI-Text runtime checks and split manifests.

Does not collect trajectories. Parallel to scripts/prepare_alfworld.py.

Use the isolated BabyAI venv (old gym API + flowersteam BabyAI-Text):

  source /path/to/babyai-venv/bin/activate
  unset LD_LIBRARY_PATH   # avoid host PyTorch 3.12 libs colliding with the venv
  python scripts/prepare_babyai.py --smoke-test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/babyai.yaml"
MANIFEST_DIR = ROOT / "data/manifests/babyai"
ASSET_DIR = ROOT / "data/babyai"

# BabyAI / gym-minigrid action ids used by the flowersteam wrapper.
ACTION_NAMES = [
    "turn left",
    "turn right",
    "go forward",
    "pick up",
    "drop",
    "toggle",
    "done",
]


def load_config(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def _reset(env):
    """Support both gym<0.26 (obs) and gym>=0.26 (obs, info)."""
    result = env.reset()
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, {}


def _step(env, action: int):
    """Support old (obs, reward, done, info) and new 5-tuple step APIs."""
    result = env.step(action)
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        done = bool(terminated or truncated)
        return observation, float(reward), done, info
    observation, reward, done, info = result
    return observation, float(reward), bool(done), info


def text_from_env(env, info: dict | None = None) -> str:
    """Join BabyAI-Text description strings into one observation."""
    descriptions = None
    if info and isinstance(info, dict):
        descriptions = info.get("descriptions")
    if not descriptions:
        unwrapped = env.unwrapped
        if not hasattr(unwrapped, "language"):
            unwrapped.language = "english"
        descriptions = unwrapped.gen_graph().get("descriptions", [])
    return ", ".join(descriptions) if descriptions else ""


def smoke_test(env_id: str, seed: int = 0) -> dict:
    """Reset one BabyAI-Text env, read a text observation, and take one step."""
    try:
        import gym
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "gym is required for BabyAI-Text. "
            "Activate the BabyAI venv and install requirements-babyai.txt."
        ) from exc

    try:
        import babyai_text  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "babyai_text is not installed. Install flowersteam "
            "Grounding_LLMs_with_online_RL/babyai-text (babyai + gym-minigrid + babyai_text)."
        ) from exc

    try:
        env = gym.make(env_id)
    except Exception as exc:
        raise SystemExit(
            f"Could not make env {env_id!r}. Check configs/babyai.yaml.\n"
            f"Underlying error: {exc}"
        ) from exc

    if hasattr(env, "seed"):
        env.seed(seed)
    observation, info = _reset(env)
    # Some gym wrappers only put text descriptions into info after step;
    # gen_graph always works on the unwrapped MiniGrid.
    text = text_from_env(env, info)
    mission = getattr(env.unwrapped, "mission", None)
    carrying = getattr(env.unwrapped, "carrying", None)
    facing = int(getattr(env.unwrapped, "agent_dir", -1))

    next_observation, reward, done, step_info = _step(env, 0)
    next_text = text_from_env(env, step_info)
    env.close()
    return {
        "env_id": env_id,
        "seed": seed,
        "mission": mission,
        "observation_text": text,
        "next_observation_text": next_text,
        "holding": None if carrying is None else f"{carrying.color} {carrying.type}",
        "facing": facing,
        "action_names": ACTION_NAMES,
        "reward": reward,
        "done": done,
        "raw_observation_type": type(observation).__name__,
        "ok": bool(text or next_text or mission),
    }


def write_placeholder_manifests() -> None:
    """Create empty allowlists until collect_babyai.py fills real episode ids."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        path = MANIFEST_DIR / f"{split}.json"
        if path.exists():
            continue
        payload = {
            "split": split,
            "env": None,
            "episodes": [],
            "note": "Filled by scripts/collect_babyai.py after successful rollouts.",
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Reset and step one env; do not write trajectories",
    )
    parser.add_argument(
        "--write-manifests",
        action="store_true",
        help="Write empty train/test manifest stubs under data/manifests/babyai/",
    )
    args = parser.parse_args()

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    env_id = config["env"]["id"]

    if args.write_manifests:
        write_placeholder_manifests()
        print(f"Wrote manifest stubs under {MANIFEST_DIR}")

    if args.smoke_test:
        report = smoke_test(env_id, seed=int(config["env"].get("seed", 0)))
        print(json.dumps(report, indent=2))
        if not report.get("ok"):
            raise SystemExit("Smoke test did not produce a text observation")
        return

    if not args.write_manifests:
        parser.print_help()
        print("\nTypical first commands:")
        print("  source /path/to/babyai-venv/bin/activate && unset LD_LIBRARY_PATH")
        print("  python scripts/prepare_babyai.py --write-manifests")
        print("  python scripts/prepare_babyai.py --smoke-test")


if __name__ == "__main__":
    main()
