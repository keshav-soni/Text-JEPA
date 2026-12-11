"""Causal state QA for BabyAI-Text Local expert trajectories."""
import random
import re

LANDMARKS = tuple(f"{color} {kind}" for color in ("red", "green", "blue", "purple", "yellow", "grey")
                  for kind in ("ball", "box", "key"))
FACINGS = ((1, 0), (0, 1), (-1, 0), (0, -1))
HEADINGS = ("same", "right", "opposite", "left")
PROMPTS = {
    "front_tile": "What is on the tile directly ahead? Answer wall, empty, or the object's color and type.",
    "relative_heading": "Which way are you facing relative to your heading at episode start? Answer same, right, opposite, or left.",
    "last_sighting_recency": "When was the {landmark} last visible within the last 16 observations, including now? Answer now, 1-3, 4-7, 8-15, or not seen.",
    "remembered_landmark_position": "Where was the {landmark} last seen within the last 16 observations, including now? From your current pose, answer signed right,forward tile offsets or not seen.",
}
SIGHT = re.compile(r"You see a (.+?) (\d+) steps? (left|right|forward)(?: and (\d+) steps? forward)?")


def visible_tiles(obs):
    tiles = {}
    for clause in obs.split(", "):
        if clause.startswith("You carry a "):
            continue
        match = SIGHT.fullmatch(clause)
        if not match:
            raise ValueError(f"Unknown BabyAI observation clause: {clause!r}")
        name, n, axis, forward = match.groups()
        if name != "wall" and name not in LANDMARKS:
            raise ValueError(f"Unknown tile: {name}")
        right = int(n) * {"left": -1, "right": 1, "forward": 0}[axis]
        offset = (right, int(n) if axis == "forward" else int(forward or 0))
        if offset in tiles:
            raise ValueError(f"Duplicate tile at {offset}")
        tiles[offset] = name
    return tiles


def age_bin(age):
    if age is None or age >= 16:
        return "not seen"
    if age == 0:
        return "now"
    if age <= 3:
        return "1-3"
    return "4-7" if age <= 7 else "8-15"


def episode_questions(episode):
    """Yield one query per subtype/frame. Only observations through t affect sampling."""
    rng = random.Random(episode["trajectory_id"])
    excluded = {name for name in LANDMARKS if name in episode["task_desc"]}
    last_seen = {}
    initial = episode["steps"][0]["facing"]
    for t, step in enumerate(episode["steps"]):
        facing = step["facing"]
        fx, fy = FACINGS[facing]
        x, y = step["agent_pos"]
        tiles = visible_tiles(step["obs"])
        excluded.add(step["holding"])
        for (right, forward), name in tiles.items():
            if name == "wall":
                continue
            cell = x - fy * right + fx * forward, y + fx * right + fy * forward
            if name in last_seen and last_seen[name][1] != cell:
                excluded.add(name)  # indistinguishable instances or a moved landmark
            last_seen[name] = t, cell

        groups = {}
        for name in LANDMARKS:
            if name not in excluded:
                lag = t - last_seen[name][0] if name in last_seen else None
                groups.setdefault(age_bin(lag), []).append(name)
        bucket = rng.choice(sorted(groups))
        name = rng.choice(groups[bucket])
        meta = dict(landmark=name, recency=bucket, last_seen=None)
        position = "not seen"
        if bucket != "not seen":
            when, (lx, ly) = last_seen[name]
            dx, dy = lx - x, ly - y
            position = f"{-fy * dx + fx * dy},{fx * dx + fy * dy}"
            meta["last_seen"] = when
        yield {
            "front_tile": (tiles.get((0, 1), "empty"), {}),
            "relative_heading": (HEADINGS[(facing - initial) % 4], {}),
            "last_sighting_recency": (bucket, meta),
            "remembered_landmark_position": (position, meta),
        }
