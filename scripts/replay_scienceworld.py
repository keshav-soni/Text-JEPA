"""Replay a small set of ScienceWorld training episodes and print a JSON trace."""

import json
import re

from scienceworld import ScienceWorldEnv


PILOT_TASKS = ("find-living-thing", "find-non-living-thing", "boil")
ROOM_NAME = re.compile(r"^This (?:room|outside location) is called the ([^.]+)\.")


def frame(observation, info):
    room = ROOM_NAME.match(info["look"])
    if room is None:
        raise ValueError(f"Unexpected room description: {info['look']!r}")
    return {
        "observation": observation,
        "room": room.group(1),
        "inventory": info["inv"].strip(),
    }


def replay(env, task):
    env.load(task)
    variation = min(env.get_variations_train())
    env.load(task, variation, generateGoldPath=True)
    actions = env.get_gold_action_sequence()
    if not actions or actions[0].startswith("ERROR"):
        raise RuntimeError(f"No gold path for {task} variation {variation}: {actions}")

    observation, info = env.reset()
    initial = frame(observation, info)
    transitions = []
    done = False
    for action in actions:
        observation, _, done, info = env.step(action)
        transitions.append({"action": action, **frame(observation, info)})
        if done:
            break

    return {
        "task": task,
        "variation": variation,
        "goal": info["taskDesc"],
        "initial": initial,
        "transitions": transitions,
        "done": done,
        "score": info["score"],
    }


def main():
    env = ScienceWorldEnv()
    try:
        episodes = [replay(env, task) for task in PILOT_TASKS]
    finally:
        env.close()
    print(json.dumps(episodes, indent=2))
    return 0 if all(ep["done"] and ep["score"] == 100 for ep in episodes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
