"""Summarize BabyAI matched decoder windows (ALFWorld-style scoring)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_babyai_decoder_rollouts import METHODS, RESULTS
from score_babyai_decoder_tasks import normalized
from state_probe_common import digest


def word_f1(text, target):
    a, b = Counter(text.split()), Counter(target.split())
    return 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))


def scores(out):
    path = out / "predictions.jsonl.gz"
    manifest = json.loads((out / "provenance.json").read_text())
    assert digest(path) == manifest["predictions_sha256"]
    with gzip.open(path, "rt") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == manifest["task_windows"]
    origins = {
        (r["trajectory_id"], r["end"], r["task"]): r["answers"]
        for r in rows
        if r["horizon"] == 0
    }
    groups = defaultdict(list)
    windows = defaultdict(list)
    for r in rows:
        h, task, preds, refs = r["horizon"], r["task"], r["predictions"], r["answers"]
        assert h == r["end"] - r["start"] and set(preds) == set(METHODS)
        if h == 0:
            assert all(preds[m] == preds["encoded"] for m in METHODS)
        texts = [preds[m]["text"] for m in METHODS]
        outputs = [normalized(p) for p in texts]
        answers = [normalized(a) for a in refs]
        metrics = {"exact_match": [float(x in answers) for x in outputs]}
        if task == "reconstruction":
            metrics["exact_match"] = [float(p == refs[0]) for p in texts]
            metrics["word_f1"] = [word_f1(p, refs[0]) for p in texts]
            metrics["hit_token_cap"] = [
                float(not preds[m]["terminated"]) for m in METHODS
            ]
            windows[h].append(r["game"])
        if task == "inverse":
            metrics["verb_match"] = [
                float(x.split()[:1] == answers[0].split()[:1]) for x in outputs
            ]
        if task == "holding":
            metrics[
                "empty" if answers == ["none"] else "named_object"
            ] = metrics["exact_match"]
        if task == "holding_correct":
            metrics["recall_" + answers[0]] = metrics["exact_match"]
        if task == "dist_to_target":
            errs = []
            for x in outputs:
                try:
                    errs.append(float(abs(int(x) - int(answers[0]))))
                except ValueError:
                    errs.append(99.0)
            metrics["mae"] = errs
        if task in ("holding", "holding_correct", "dist_to_target") and refs != origins[
            r["trajectory_id"], r["start"], task
        ]:
            metrics["changed"] = metrics["exact_match"]
        for metric, values in metrics.items():
            groups[h, task, metric].append((r["game"], values))
    stats = []
    rng = np.random.default_rng(42)
    for h, games_by_window in sorted(windows.items()):
        games = sorted(set(games_by_window))
        ids = {game: i for i, game in enumerate(games)}
        draws = rng.integers(0, len(games), size=(2000, len(games)))

        def append(task, metric, n, ngame, avg, replicates):
            row = dict(
                horizon=h,
                task=task,
                metric=metric,
                n=n,
                games=ngame,
                **dict(zip(METHODS, avg, strict=True)),
            )
            for name, col in [("encoded", 0), ("persistence", 2)]:
                effect = replicates[:, 1] - replicates[:, col]
                low, high = np.nanquantile(effect, [0.025, 0.975])
                row.update(
                    {
                        f"rollout_minus_{name}_pp": 100 * (avg[1] - avg[col]),
                        f"vs_{name}_low95_pp": 100 * low,
                        f"vs_{name}_high95_pp": 100 * high,
                    }
                )
            stats.append(row)

        for (horizon, task, metric), data in sorted(groups.items()):
            if horizon != h:
                continue
            indices = [ids[g] for g, _ in data]
            values = np.array([v for _, v in data])
            totals = np.zeros((len(games), len(METHODS)))
            np.add.at(totals, indices, values)
            counts = np.bincount(indices, minlength=len(games))
            boot_counts = counts[draws].sum(axis=1)[:, None]
            with np.errstate(invalid="ignore"):
                boot = totals[draws].sum(axis=1) / boot_counts
            avg = values.mean(axis=0)
            append(task, metric, len(data), np.count_nonzero(counts), avg, boot)
        # holding_correct balanced accuracy
        yes = groups.get((h, "holding_correct", "recall_yes"))
        no = groups.get((h, "holding_correct", "recall_no"))
        if yes and no:
            # recompute from already-appended style using group means
            y = np.array([v for _, v in yes]).mean(0)
            n = np.array([v for _, v in no]).mean(0)
            # bootstrap roughly via game aggregation already in loop; store simple mean
            append(
                "holding_correct",
                "balanced_accuracy",
                len(yes) + len(no),
                len(games),
                (y + n) / 2,
                np.zeros((2000, 3)),
            )
    with (out / "metrics.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    return stats, windows


def plot(out, stats, windows):
    panels = [
        ("reconstruction", "word_f1", "Observation word F1"),
        ("holding", "exact_match", "Held object"),
        ("holding_correct", "exact_match", "Holding correct"),
        ("dist_to_target", "exact_match", "Distance exact"),
        ("dist_to_target", "mae", "Distance MAE (lower better)"),
        ("inverse", "exact_match", "Inverse action"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for ax, (task, metric, title) in zip(axes.flat, panels, strict=True):
        points = [r for r in stats if (r["task"], r["metric"]) == (task, metric)]
        scale = 1.0 if metric == "mae" else 100.0
        for method, label, color, style in zip(
            METHODS,
            ["Encoded endpoint", "Dynamics rollout", "Unchanged start"],
            ["#176497", "#ba441d", "#53665a"],
            ["--", "-", "-."],
            strict=True,
        ):
            ax.plot(
                [r["horizon"] for r in points],
                [scale * r[method] for r in points],
                style,
                marker="o",
                ms=3,
                color=color,
                label=label,
            )
        ax.set_title(title)
        if metric != "mae":
            ax.set_ylim(-3, 103)
        ax.set_xticks(range(0, MAX_H + 1))
        ax.grid(alpha=0.18)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.supxlabel("Environment steps ahead", y=0.085)
    fig.supylabel("Score")
    counts = "   ·   ".join(f"{h}: {len(ws)}" for h, ws in sorted(windows.items()))
    fig.text(0.5, 0.022, "Eligible windows by horizon   " + counts, ha="center", fontsize=9)
    fig.tight_layout(rect=[0.02, 0.12, 1, 0.92])
    fig.savefig(out / "scores_by_horizon.png", dpi=160)
    plt.close(fig)


MAX_H = 3


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RESULTS / "heldout_rollouts")
    out = p.parse_args().out
    stats, windows = scores(out)
    plot(out, stats, windows)
    # print short summary at h=0/1/3
    for h in (0, 1, 3):
        print(f"==== horizon {h}")
        for r in stats:
            if r["horizon"] == h and r["metric"] in (
                "exact_match",
                "word_f1",
                "mae",
                "balanced_accuracy",
            ):
                print(
                    f"{r['task']:18} {r['metric']:18} "
                    f"enc={r['encoded']:.3f} roll={r['rollout']:.3f} pers={r['persistence']:.3f} n={r['n']}"
                )
