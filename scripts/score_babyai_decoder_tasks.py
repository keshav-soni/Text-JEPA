"""Score BabyAI decoder short-answer predictions (no simulator replay)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from decoder_task_io import task_rows
from state_probe_common import save


def normalized(text: str) -> str:
    return " ".join(text.strip().lower().rstrip(".").split())


def score(data: Path, split: str, predictions: dict[str, str]) -> dict:
    examples = {}
    groups = defaultdict(list)
    for row in task_rows(data, split):
        examples[row["id"]] = row
        groups[row["task"]].append(row)
    if not predictions or not predictions.keys() <= examples.keys():
        raise ValueError("Predictions must contain IDs from the selected split")
    measurements = defaultdict(lambda: defaultdict(list))
    for key, pred in predictions.items():
        row = examples[key]
        task = row["task"]
        answers = [normalized(a) for a in row["answers"]]
        guess = normalized(pred)
        metrics = measurements[task]
        exact = guess in answers
        metrics["reference_match"].append(exact)
        if "recency" in row:
            metrics["recency_" + row["recency"]].append(exact)
            if row["recency"] not in ("now", "not seen"):
                metrics["hidden_previously_seen"].append(exact)
        elif task == "front_tile":
            kind = answers[0] if answers[0] in ("empty", "wall") else "object"
            metrics["tile_" + kind].append(exact)
        elif task == "relative_heading":
            metrics["heading_" + answers[0]].append(exact)
        elif task == "inverse":
            verb = answers[0].split()[0]
            metrics["verb_match"].append(bool(guess) and guess.split()[0] == verb)
            metrics["command_match_verb_" + verb].append(exact)
    result = {}
    for task, metrics in sorted(measurements.items()):
        scores = {
            k: dict(n=len(v), score=mean(v))
            for k, v in metrics.items()
        }
        if task == "inverse":
            verb_keys = [k for k in metrics if k.startswith("command_match_verb_")]
            if verb_keys:
                scores["macro_command_match_by_verb"] = mean(
                    mean(metrics[k]) for k in verb_keys
                )
        result[task] = dict(
            scored=len(metrics["reference_match"]),
            available=len(groups[task]),
            metrics=scores,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/decoder_tasks/babyai")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    preds = {}
    with args.predictions.open() as stream:
        for line in stream:
            row = json.loads(line)
            preds[row["id"]] = row["prediction"]
    result = score(args.data, args.split, preds)
    save(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
