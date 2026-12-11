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

from evaluate_babyai_decoder_rollouts import MAX_HORIZON, METHODS, RESULTS
from score_babyai_decoder_tasks import normalized
from state_probe_common import digest


def word_f1(text, target):
    a, b = Counter(text.split()), Counter(target.split())
    return 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))


def scores(out, variants=()):
    methods = (*METHODS, *variants)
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
        assert h == r["end"] - r["start"] and set(preds) == set(methods)
        if h == 0:
            assert all(preds[m] == preds["encoded"] for m in METHODS)
            for m in variants:
                if task == "reconstruction":
                    assert preds[m]["text"] == refs[0]
                else:
                    assert preds[m] == preds["encoded"]
        texts = [preds[m]["text"] for m in methods]
        outputs = [normalized(p) for p in texts]
        answers = [normalized(a) for a in refs]
        metrics = {"exact_match": [float(x in answers) for x in outputs]}
        if task == "reconstruction":
            metrics["exact_match"] = [float(p == refs[0]) for p in texts]
            metrics["word_f1"] = [word_f1(p, refs[0]) for p in texts]
            metrics["hit_token_cap"] = [
                float(not preds[m]["terminated"]) for m in methods
            ]
            windows[h].append(r["game"])
        if task == "inverse":
            metrics["verb_match"] = [
                float(x.split()[:1] == answers[0].split()[:1]) for x in outputs
            ]
        if "recency" in r:
            metrics["recency_" + r["recency"]] = metrics["exact_match"]
            if r["recency"] not in ("now", "not seen"):
                metrics["hidden_previously_seen"] = metrics["exact_match"]
                if r["last_seen"] <= r["start"]:
                    metrics["hidden_seen_by_origin"] = metrics["exact_match"]
        if task in ("front_tile", "relative_heading") and refs != origins[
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
                **dict(zip(methods, avg, strict=True)),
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
            for col, name in enumerate(variants, start=len(METHODS)):
                effect = 100 * (replicates[:, col] - replicates[:, 1])
                low, high = np.nanquantile(effect, [0.025, 0.975])
                row[f"{name}_minus_rollout_pp"] = 100 * (avg[col] - avg[1])
                row[f"{name}_vs_rollout_low95_pp"] = low
                row[f"{name}_vs_rollout_high95_pp"] = high
            stats.append(row)

        for (horizon, task, metric), data in sorted(groups.items()):
            if horizon != h:
                continue
            indices = [ids[g] for g, _ in data]
            values = np.array([v for _, v in data])
            totals = np.zeros((len(games), len(methods)))
            np.add.at(totals, indices, values)
            counts = np.bincount(indices, minlength=len(games))
            boot_counts = counts[draws].sum(axis=1)[:, None]
            with np.errstate(invalid="ignore"):
                boot = totals[draws].sum(axis=1) / boot_counts
            avg = values.mean(axis=0)
            append(task, metric, len(data), np.count_nonzero(counts), avg, boot)
    with (out / "metrics.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    return stats, windows


def plot(out, stats, windows, variants=()):
    panels = [
        ("reconstruction", "word_f1", "Observation word F1"),
        ("front_tile", "exact_match", "Front tile"),
        ("last_sighting_recency", "exact_match", "Last-sighting recency"),
        ("remembered_landmark_position", "exact_match", "Remembered landmark position"),
        ("relative_heading", "exact_match", "Heading from episode start"),
        ("inverse", "exact_match", "Inverse action"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    styles = {
        "encoded": ("Encoded endpoint", "#176497", "--"),
        "rollout": ("Latent WM + decoder", "#ba441d", "-"),
        "persistence": ("Unchanged start", "#53665a", "-."),
        "sft": ("Generative SFT", "#007f82", "-"),
        "zero_shot": ("Zero-shot", "#8463ab", "--"),
        "three_shot": ("Three-shot", "#ae7626", ":"),
    }
    methods = ("rollout", "persistence", *variants) if variants else METHODS
    for ax, (task, metric, title) in zip(axes.flat, panels, strict=True):
        points = [r for r in stats if (r["task"], r["metric"]) == (task, metric)
                  and (r["horizon"] > 0 or not variants)]
        for method in methods:
            label, color, style = styles[method]
            ax.plot(
                [r["horizon"] for r in points],
                [100 * r[method] for r in points],
                style,
                marker="o",
                ms=3,
                color=color,
                label=label,
            )
        ax.set_title(title)
        ax.set_ylim(-3, 103)
        ax.set_xticks(range(0, MAX_HORIZON + 1))
        ax.grid(alpha=0.18)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=len(methods),
        frameon=False,
    )
    fig.supxlabel("Environment steps ahead", y=0.085)
    fig.supylabel("Score (%)")
    counts = "   ·   ".join(f"{h}: {len(ws)}" for h, ws in sorted(windows.items()))
    fig.text(0.5, 0.022, "Eligible windows by horizon   " + counts, ha="center", fontsize=9)
    fig.tight_layout(rect=[0.02, 0.12, 1, 0.92])
    fig.savefig(out / "scores_by_horizon.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RESULTS / "heldout_rollouts_3k")
    out = p.parse_args().out
    stats, windows = scores(out)
    plot(out, stats, windows)
    # print short summary at h=0/1/3
    for h in (0, 1, 3):
        print(f"==== horizon {h}")
        for r in stats:
            if r["horizon"] == h and r["metric"] in ("exact_match", "word_f1"):
                print(
                    f"{r['task']:18} {r['metric']:18} "
                    f"enc={r['encoded']:.3f} roll={r['rollout']:.3f} pers={r['persistence']:.3f} n={r['n']}"
                )
