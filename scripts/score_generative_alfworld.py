"""Score matched ALFWorld forecast windows and paired differences from the latent WM."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from decoder_task_io import rows
from generative_alfworld import DATA, RESULT, episodes
from score_decoder_rollouts import word_f1
from score_decoder_tasks import normalized
from state_probe_common import digest, save

LATENT = DATA.parents[2] / "results/alfworld/text-jepa/decoder_tasks"


def summarize(run, out, gold_run=None):
    cfg = json.loads((run / "config.json").read_text())
    finished = json.loads((run / "complete.json").read_text())
    split = cfg["split"]
    tids = set(cfg["trajectory_ids"])
    data = episodes()
    trajectories = data[split]
    training_responses = defaultdict(set)
    for episode in data["train"].values():
        for command, feedback in zip(
            episode.actions, episode.observations[1:], strict=True
        ):
            training_responses[command].add(feedback)
    reference_dir = LATENT / (
        "validation_rollouts" if split == "dev" else "heldout_rollouts"
    )
    ref_path = reference_dir / "predictions.jsonl.gz"
    assert (
        digest(ref_path)
        == json.loads((reference_dir / "provenance.json").read_text())[
            "predictions_sha256"
        ]
    )
    reference = {}
    for r in rows(ref_path):
        if r["trajectory_id"] in tids:
            reference[r["trajectory_id"], r["start"], r["end"], r["task"]] = r
    scored = defaultdict(list)
    lookup = {}
    for family in ["state", "inverse"]:
        for item in rows(DATA / f"{family}_{split}.jsonl.gz"):
            if item["trajectory_id"] in tids:
                lookup[item["trajectory_id"], item["timestep"], item["task"]] = item

    gold_dir = (gold_run or run) / "reader_native_gold"
    gold = {}
    if gold_run or (gold_dir / "complete.json").exists():
        gold_cfg = json.loads(((gold_run or run) / "config.json").read_text())
        assert gold_cfg["split"] == split and gold_cfg["dataset"] == cfg["dataset"]
        assert tids <= set(gold_cfg["trajectory_ids"])
        files = json.loads((gold_dir / "complete.json").read_text())
        name = "horizon_00.jsonl.gz"
        assert digest(gold_dir / name) == files[name]
        for item in rows(gold_dir / name):
            if item["trajectory_id"] in tids:
                gold[item["trajectory_id"], item["end"], item["task"]] = item

    def record(series, task, metric, h, ep, subset, value, baseline, real=None):
        scored[series, task, metric, h, subset].append((ep.game, value, baseline, real))

    for h in range(1, cfg["horizon"] + 1):
        p = run / f"horizon_{h:02d}.jsonl.gz"
        assert digest(p) == finished["files"][p.name]
        seen = set()
        for r in rows(p):
            tid, s, t = r["trajectory_id"], r["start"], r["end"]
            key = tid, s, t
            assert key not in seen and tid in tids and t == s + h
            seen.add(key)
            ref = reference[tid, s, t, "reconstruction"]
            ep = trajectories[tid]
            observation = ep.observations[t]
            assert [observation] == ref["answers"]
            latent = ref["predictions"]["rollout"]["text"]
            valid = lookup[tid, t, "previous_valid"]["answers"][0] == "yes"
            command = ep.actions[t - 1]
            distinct = len(training_responses[command])
            ambiguity = (
                "command_unseen"
                if distinct == 0
                else (
                    "command_one_training_response"
                    if distinct == 1
                    else "command_multiple_training_responses"
                )
            )
            for subset in [
                "all",
                "valid" if valid else "invalid",
                "verb=" + command.split()[0],
                ambiguity,
            ]:
                for metric, fn in [
                    ("exact", lambda p, y: float(p == y)),
                    ("word_f1", word_f1),
                ]:
                    record(
                        "forecast",
                        "observation",
                        metric,
                        h,
                        ep,
                        subset,
                        fn(r["prediction"], observation),
                        fn(latent, observation),
                    )
            record(
                "forecast",
                "observation",
                "cap_rate",
                h,
                ep,
                "all",
                float(not r["terminated"]),
                float(not ref["predictions"]["rollout"]["terminated"]),
            )
        assert len(seen) == sum(
            max(0, len(trajectories[tid].actions) - h + 1) for tid in tids
        )
    reader_files = {}
    for reader in ["shared", "native", "native_gold"]:
        d = run / f"reader_{reader}"
        if not (d / "complete.json").is_file():
            continue
        hashes = json.loads((d / "complete.json").read_text())
        expected_horizons = (
            [0] if reader == "native_gold" else range(1, cfg["horizon"] + 1)
        )
        assert set(hashes) == {f"horizon_{h:02d}.jsonl.gz" for h in expected_horizons}
        reader_config = json.loads((d / "config.json").read_text())
        assert reader_config["forecasts"] == digest(run / "complete.json")
        reader_files[reader] = dict(config=reader_config, files=hashes)
        for name, sha in hashes.items():
            assert digest(d / name) == sha
            seen = set()
            horizon = int(name[8:10])
            for r in rows(d / name):
                tid, s, t, task = r["trajectory_id"], r["start"], r["end"], r["task"]
                assert t - s == horizon == r["horizon"]
                key = (tid, s, t, task)
                assert key not in seen
                seen.add(key)
                ref = reference[tid, s, t, task]
                ep = trajectories[tid]
                assert r["answers"] == ref["answers"]

                def correct(text):
                    return float(
                        normalized(text) in [normalized(a) for a in r["answers"]]
                    )

                value = correct(r["prediction"])
                # Masked-command inverse has a different input contract.
                base = (
                    None
                    if reader.startswith("native") and task == "inverse"
                    else correct(ref["predictions"]["rollout"]["text"])
                )
                real = None
                if reader == "native" and gold:
                    control = gold[tid, t, task]
                    assert control["answers"] == r["answers"]
                    real = correct(control["prediction"])
                subsets = ["all"]
                if task == "object_location":
                    subsets.append(
                        "evidence_before_forecast"
                        if lookup[tid, t, task]["evidence_timestep"] <= s
                        else "evidence_during_forecast"
                    )
                if task == "previous_valid":
                    subsets.append("valid" if r["answers"] == ["yes"] else "invalid")
                if task == "holding":
                    subsets.append("holding" if r["answers"] != ["none"] else "empty")
                if (
                    task in ("holding", "agent_location")
                    and lookup[tid, s, task]["answers"] != r["answers"]
                ):
                    subsets.append("changed")
                if task == "inverse":
                    subsets.extend(
                        [
                            "verb=" + ep.actions[t - 1].split()[0],
                            (
                                "valid"
                                if lookup[tid, t, "previous_valid"]["answers"]
                                == ["yes"]
                                else "invalid"
                            ),
                        ]
                    )
                for subset in subsets:
                    record(
                        reader,
                        task,
                        "exact",
                        r["horizon"],
                        ep,
                        subset,
                        value,
                        base,
                        real,
                    )
                if task == "inverse":
                    expected = normalized(r["answers"][0]).split()[:1]

                    def verb_match(text):
                        return float(normalized(text).split()[:1] == expected)

                    record(
                        reader,
                        task,
                        "verb_match",
                        horizon,
                        ep,
                        "all",
                        verb_match(r["prediction"]),
                        (
                            verb_match(ref["predictions"]["rollout"]["text"])
                            if reader == "shared"
                            else None
                        ),
                        verb_match(control["prediction"]) if real is not None else None,
                    )
            assert len(seen) == sum(1 for tid, t, task in lookup if t >= horizon)

    stats = []
    for (series, task, metric, h, subset), values in sorted(scored.items()):
        games, ids = np.unique([v[0] for v in values], return_inverse=True)
        value = np.array([v[1] for v in values])
        row = dict(
            series=series,
            task=task,
            metric=metric,
            horizon=h,
            subset=subset,
            n=len(value),
            games=len(games),
            score=value.mean(),
            latent="",
            difference="",
            ci_low="",
            ci_high="",
            native_real_history="",
            difference_from_real="",
        )
        if values[0][3] is not None:
            real = np.array([v[3] for v in values])
            row.update(
                native_real_history=real.mean(),
                difference_from_real=(value - real).mean(),
            )
        if values[0][2] is not None:
            baseline = np.array([v[2] for v in values])
            row.update(latent=baseline.mean(), difference=(value - baseline).mean())
            if subset == "all":
                counts = np.bincount(ids)
                delta = np.bincount(ids, weights=value - baseline)
                draws = np.random.default_rng(42).integers(
                    len(games), size=(2000, len(games))
                )
                row["ci_low"], row["ci_high"] = np.quantile(
                    delta[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975]
                )
        stats.append(row)
    for series in ("shared", "native", "native_gold"):
        for h in range(cfg["horizon"] + 1):
            by_class = {
                r["subset"]: r
                for r in stats
                if r["series"] == series
                and r["horizon"] == h
                and r["task"] == "previous_valid"
                and r["metric"] == "exact"
            }
            if {"valid", "invalid"} <= by_class.keys():
                row = dict(
                    by_class["all"], metric="balanced_accuracy", ci_low="", ci_high=""
                )
                for col in [
                    "score",
                    "latent",
                    "difference",
                    "native_real_history",
                    "difference_from_real",
                ]:
                    if row[col] != "":
                        row[col] = (
                            by_class["valid"][col] + by_class["invalid"][col]
                        ) / 2
                stats.append(row)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "metrics.tmp"
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    tmp.replace(out / "metrics.csv")
    output = out / "predictions.jsonl.gz"
    tmp = output.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as stream:
        for series, folder in [
            ("forecast", run),
            *(
                (key, run / f"reader_{key}")
                for key in ("native", "native_gold", "shared")
            ),
        ]:
            if not (folder / "complete.json").exists():
                continue
            for file in sorted(folder.glob("horizon_*.jsonl.gz")):
                for r in rows(file):
                    if series == "forecast":
                        r.update(
                            task="observation",
                            answers=[
                                trajectories[r["trajectory_id"]].observations[r["end"]]
                            ],
                        )
                    r.update(series=series, game=trajectories[r["trajectory_id"]].game)
                    stream.write(json.dumps(r) + "\n")
    tmp.replace(output)
    save(
        out / "provenance.json",
        dict(
            run=str(run.resolve()),
            split=split,
            trajectories=len(tids),
            games=finished["games"],
            forecast_config=cfg,
            forecast_hashes=finished["files"],
            readers=reader_files,
            latent_predictions_sha256=digest(ref_path),
            native_real_history_sha256=(
                digest(gold_dir / "horizon_00.jsonl.gz") if gold else None
            ),
            metrics_sha256=digest(out / "metrics.csv"),
            predictions_sha256=digest(output),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--gold-run",
        type=Path,
        help="Run containing native_gold predictions for these endpoints",
    )
    args = p.parse_args()
    summarize(args.run, args.out or RESULT / args.run.name, args.gold_run)
