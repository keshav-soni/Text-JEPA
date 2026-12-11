import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
metrics = root / 'metrics.csv'
output = root / 'alfworld_decoder_evaluation.pdf'
preview = root / 'alfworld_decoder_evaluation.png'
with metrics.open(newline="") as source:
    rows = list(csv.DictReader(source))

tasks = [
    ("reconstruction", "word_f1", "Observation reconstruction (F1)"),
    ("agent_location", "exact_match", "Agent location"),
    ("holding", "exact_match", "Held object"),
    ("previous_valid", "exact_match", "Previous command validity"),
    ("object_location", "exact_match", "Object location"),
]
styles = {
    "rollout": dict(label="Action-conditioned rollout", color="#006F84", linewidth=1.7,
                    marker="o", markersize=2.25, markevery=(0, 2)),
    "encoded": dict(label="Encoded endpoint", color="#B05518", linewidth=1.1,
                    linestyle=(0, (4, 2.6)), marker="s", markerfacecolor="white",
                    markersize=2.6, markevery=(1, 2)),
    "persistence": dict(label="Persistent state", color="#68568B", linewidth=1.45,
                        linestyle=(0, (1, 1.6))),
}
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "pdf.fonttype": 42,
                     "text.color": "#202528", "axes.labelcolor": "#202528",
                     "xtick.color": "#202528", "ytick.color": "#202528"})
fig = plt.figure(figsize=(16/2.54, 3.54))
fig.subplots_adjust(left=.09, right=.987, bottom=.14, top=.817, wspace=.17, hspace=.39)
grid = fig.add_gridspec(2, 6)
axes = []
for row, col in [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3)]:
    shared = axes[0] if axes else None
    ax = fig.add_subplot(grid[row, col:col+2], sharex=shared, sharey=shared)
    ax.tick_params(labelbottom=row == 1, labelleft=col == row)
    axes.append(ax)
for ax, (task, metric, label) in zip(axes, tasks, strict=True):
    data = sorted((r for r in rows if (r["task"], r["metric"]) == (task, metric) and int(r["horizon"]) <= 7),
                  key=lambda r: int(r["horizon"]))
    horizons = [int(r["horizon"]) for r in data]
    assert horizons == list(range(8)) and int(data[-1]["games"]) == 87
    ax.set_title(label, fontsize=9.7, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D3D8DA", linewidth=.45)
    ax.spines[:].set_visible(False)
    ax.set(ylim=(-2, 105), xlim=(-.16, 7.16), yticks=range(0, 101, 25), xticks=range(8))
    ax.tick_params(length=0, pad=2.5)
    for method, style in styles.items():
        scores = [100 * float(r[method]) for r in data]
        assert all(0 <= v <= 100 for v in scores)
        ax.plot(horizons, scores, markeredgewidth=.7, **style)
fig.text(.016, .475, "Score (%)", rotation=90, ha="center", va="center", size=9.5)
fig.text(.534, .028, "Rollout horizon (actions)", ha="center", size=9.5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(.525, .999), ncol=3, frameon=False, handlelength=2.5,
           handletextpad=.45, columnspacing=1.55, fontsize=9.1)
fig.savefig(output, metadata={"Title": "ALFWorld LLM decoder evaluation by rollout horizon"})
fig.savefig(preview, dpi=200)

# Reconcile every plotted point against an independent lookup in the source CSV.
lookup = {(r["task"], r["metric"], int(r["horizon"])): r for r in rows}
for ax, (task, metric, _) in zip(axes, tasks, strict=True):
    methods = list(styles)
    assert len(ax.lines) == len(methods)
    for line, method in zip(ax.lines, methods, strict=True):
        for h, score in line.get_xydata():
            np.testing.assert_allclose(score, 100 * float(lookup[task, metric, int(h)][method]), atol=0)
print(output, output.stat().st_size, "bytes; 120 plotted values verified")
