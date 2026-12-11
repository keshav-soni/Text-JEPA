"""Plot matched forecast and shared-reader results on one ALFWorld cohort."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from generative_alfworld import RESULT, RUN


def plot_training(run, output):
    initial = json.loads((run / "preflight.json").read_text())
    epochs = [
        json.loads(p.read_text()) for p in sorted(run.glob("epoch_*/metrics.json"))
    ]
    if not epochs:
        raise ValueError("No completed training epoch")
    with (output / "training.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(epochs[0]))
        writer.writeheader()
        writer.writerow(dict(epoch=0, updates=0, dev_ce=initial["dev_ce"]))
        writer.writerows(epochs)
    fig, ax = plt.subplots(figsize=(6.1, 3.5), layout="constrained")
    ax.plot(
        [0] + [v["updates"] for v in epochs],
        [initial["dev_ce"]] + [v["dev_ce"] for v in epochs],
        color="#155ea8",
        marker="o",
        label="Validation · 12 trajectories",
    )
    ax.plot(
        [v["updates"] for v in epochs],
        [v["train_ce"] for v in epochs],
        color="#af542f",
        marker="D",
        linestyle="--",
        label="Training · epoch average",
    )
    ax.set(
        xlabel="Optimizer updates",
        ylabel="Observation token cross-entropy (nats)",
        ylim=(0, None),
    )
    ax.grid(axis="y", color="#d6dfe5", lw=0.7)
    ax.legend(frameon=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(output / "training.png", dpi=180)
    plt.close(fig)


def plot(result_root, cohorts, output, tasks):
    styles = {
        "sft_epoch1": ("Qwen SFT · epoch 1", "#155ea8", "-", "o"),
        "sft": ("Fine-tuned Qwen", "#155ea8", "-", "o"),
        "three42": ("Three-shot Qwen", "#af542f", "--", "D"),
        "zero": ("Zero-shot Qwen", "#8373a2", "-.", "^"),
        "lookup": ("Action lookup", "#577873", ":", "s"),
        "latent": ("Text-JEPA + decoder", "#263f52", "-", "x"),
    }
    fig, axes = plt.subplots(1, len(tasks), figsize=(13.4 if len(tasks) == 3 else 11.4, 3.8), sharey=True)
    panel = None
    latent = {}
    handles = {}
    comparisons = []
    for condition, folder in cohorts.items():
        manifest = json.loads((result_root / folder / "provenance.json").read_text())
        current = (
            manifest["split"],
            sorted(manifest["forecast_config"]["trajectory_ids"]),
        )
        if panel is not None and current != panel:
            raise ValueError("The conditions use different trajectories")
        panel = current
        with (result_root / folder / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        label, color, line, marker = styles[condition]
        for i, (series, task, metric, _) in enumerate(tasks):
            points = sorted(
                (int(r["horizon"]), float(r["score"]), float(r["latent"]), int(r["n"]))
                for r in rows
                if (r["series"], r["task"], r["metric"], r["subset"])
                == (series, task, metric, "all")
            )
            if not points:
                raise ValueError(f"Missing scores for {folder}/{task}")
            ref = [(h, baseline, n) for h, _, baseline, n in points]
            if i in latent and latent[i] != ref:
                raise ValueError(f"Unmatched reference for {folder}/{task}")
            latent[i] = ref
            for h, score, baseline, n in points:
                if h == 3:
                    comparisons.append(
                        dict(
                            method=label,
                            task=task,
                            metric=metric,
                            windows=n,
                            horizon=h,
                            score=score,
                            latent=baseline,
                        )
                    )
            (handles[condition],) = axes[i].plot(
                [p[0] for p in points],
                [p[1] for p in points],
                color=color,
                linestyle=line,
                marker=marker,
                lw=2.2,
                ms=4,
                label=label,
            )
    label, color, line, marker = styles["latent"]
    for i, (_, _, _, title) in enumerate(tasks):
        ax = axes[i]
        (handles["latent"],) = ax.plot(
            [h for h, _, _ in latent[i]],
            [s for _, s, _ in latent[i]],
            label=label,
            color=color,
            linestyle=line,
            marker=marker,
            lw=1.6,
            ms=5,
        )
        ax.set_title(
            title, loc="left", fontsize=14, fontweight="bold", color="#182e40", pad=12
        )
        ax.set(ylim=(-0.02, 1.03), xticks=range(1, 11))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#d6dfe5", lw=0.7)
        ax.tick_params(length=0, pad=6, labelcolor="#4f6472")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(
        handles=list(handles.values()),
        loc="upper left",
        frameon=False,
        bbox_to_anchor=(0.055, 0.99),
        ncol=len(handles),
        fontsize=10,
        handlelength=2.6,
    )
    fig.supxlabel("Environment steps ahead", fontsize=12, color="#4f6472", y=0.025)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.72, bottom=0.18, wspace=0.13)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    with output.with_name(
        output.stem.replace("_horizons", "_three_steps") + ".csv"
    ).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "dev", "training"), required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("sft", "sft_epoch1", "three42", "zero", "lookup"),
        default=["sft", "three42", "zero", "lookup"],
    )
    args = parser.parse_args()
    if args.cohort == "training":
        plot_training(RUN / "sft", RESULT)
        parser.exit()
    folders = {
        arm: f"pilot_{arm}" if args.cohort == "pilot" else f"{arm}_dev"
        for arm in args.arms
    }
    suffix = "_epoch1" if "sft_epoch1" in args.arms else ""
    prefix = args.cohort + suffix
    plot(RESULT, folders, RESULT / f"{prefix}_horizons.png", [
        ("forecast", "observation", "word_f1", "Observation word F1"),
        ("shared", "object_location", "exact", "Object location"),
        ("shared", "inverse", "exact", "Inverse action"),
    ])
    plot(RESULT, folders, RESULT / f"{prefix}_agent_state_horizons.png", [
        ("shared", "agent_location", "exact", "Agent location"),
        ("shared", "holding", "exact", "Held object"),
    ])
