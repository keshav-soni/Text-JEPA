"""Publish a completed pilot's per-candidate curves and compact results catalog.

Requires Matplotlib; reads existing CPU-side logs and never starts training.
"""
try:
    from results_paths import result_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path

import argparse
import os
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT = Path(__file__).resolve().parents[1]
COLORS = ("#2563a6", "#c75b12", "#21845b")
FIELDS = [
    "trial_id", "record_type", "scope", "seed", "configured_learning_rate", "batch_size",
    "sigreg_weight", "sigreg_batch_scaled", "optimizer_step", "source_step_index", "processed_windows",
    "total_loss", "prediction_loss", "raw_sigreg_loss", "sigreg_discrepancy", "weighted_sigreg_loss",
    "prediction_horizon_1", "prediction_horizon_2", "prediction_horizon_3",
    "latent_avg_std", "latent_min_std", "latent_mean_norm", "latent_effective_rank",
    "identity_prediction_loss", "prediction_over_identity", "scramble_prediction_loss",
    "scramble_error_increase_percent", "identity_horizon_1", "identity_horizon_2", "identity_horizon_3",
    "scramble_horizon_1", "scramble_horizon_2", "scramble_horizon_3",
    "compute_seconds", "collation_seconds", "compute_and_collation_seconds", "scheduler_next_learning_rate",
    "trial_seconds", "trial_median_compute_seconds", "trial_median_collation_seconds",
    "trial_peak_allocated_gib", "trial_peak_reserved_gib",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def lr_name(value):
    return f"{value:.0e}".replace("e-0", "e-")


def common(trial):
    return dict(trial_id=trial["trial_id"], seed=42,
                configured_learning_rate=trial["learning_rate"], batch_size=trial["batch_size"],
                sigreg_weight=trial["sigreg_weight"], sigreg_batch_scaled=trial["sigreg_batch_scaling"])


def csv_records(trial, steps, baseline):
    rows = []
    for phase, probe in (("probe_initial", baseline), ("probe_final", trial["probe"])):
        final = phase == "probe_final"
        record = dict(common(trial), record_type=phase, scope="training_pool_eval_mode",
                      optimizer_step=trial["steps"] if final else 0,
                      processed_windows=trial["windows"] if final else 0,
                      prediction_loss=probe["prediction_loss"], raw_sigreg_loss=probe["sigreg_loss"],
                      weighted_sigreg_loss=trial["sigreg_weight"] * probe["sigreg_loss"],
                      latent_avg_std=probe["latent_avg_std"], latent_min_std=probe["latent_min_std"],
                      latent_mean_norm=probe["latent_mean_norm"], latent_effective_rank=probe["effective_rank"],
                      identity_prediction_loss=probe["identity_prediction_loss"],
                      prediction_over_identity=probe["prediction_over_identity"],
                      scramble_prediction_loss=sum(probe["scramble_mse_per_step"]),
                      scramble_error_increase_percent=100*(sum(probe["scramble_mse_per_step"])/sum(probe["model_mse_per_step"])-1))
        for prefix, key in (("prediction", "model_mse_per_step"), ("identity", "identity_mse_per_step"),
                            ("scramble", "scramble_mse_per_step")):
            record.update({f"{prefix}_horizon_{i+1}": value for i, value in enumerate(probe[key])})
        if final:
            record.update(trial_seconds=trial["trial_seconds"], trial_median_compute_seconds=trial["median_step_seconds"],
                          trial_median_collation_seconds=trial["median_collation_seconds"],
                          trial_peak_allocated_gib=trial["peak_allocated_gib"], trial_peak_reserved_gib=trial["peak_reserved_gib"])
        if not final:
            rows.append(record)
        else:
            final_record = record
    for step in steps:
        record = dict(common(trial), record_type="train_step", scope="training_batch",
                      optimizer_step=step["step"]+1, source_step_index=step["step"],
                      processed_windows=(step["step"]+1)*trial["batch_size"],
                      total_loss=step["train/total_loss"], prediction_loss=step["train/pred_loss"],
                      raw_sigreg_loss=step["train/sigreg_loss"],
                      weighted_sigreg_loss=trial["sigreg_weight"]*step["train/sigreg_loss"],
                      latent_avg_std=step["train/latent_avg_std"], latent_mean_norm=step["train/latent_mean_norm"],
                      compute_seconds=step["compute_seconds"], collation_seconds=step["collation_seconds"],
                      compute_and_collation_seconds=step["compute_seconds"]+step["collation_seconds"],
                      scheduler_next_learning_rate=step["learning_rate"])
        record.update({f"prediction_horizon_{i}":step[f"train/loss_step_{i}"] for i in (1,2,3)})
        rows.append(record)
    result = rows + [final_record]
    for record in result:
        # The historical probe evaluates two fixed batches of 32, whereas
        # training statistics use the candidate batch size. Current runs have
        # no multiplier at either scope.
        multiplier = (trial["batch_size"] if record["record_type"] == "train_step" else 32) if trial["sigreg_batch_scaling"] else 1
        record["sigreg_discrepancy"] = record["raw_sigreg_loss"] / multiplier
    return result


def style_axes(axes, xmax):
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_xlim(0, xmax)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=9)
        ax.set_xlabel("Training windows processed", fontsize=10)


def plot_candidate(path, trial, records):
    rows = [row for row in records if row["record_type"] == "train_step"]
    x = [row["processed_windows"] for row in rows]
    probes = sorted((row for row in records if row["record_type"].startswith("probe")),
                    key=lambda row: row["optimizer_step"])
    has_rank = any(row.get("latent_effective_rank") not in (None, "") for row in probes)
    fig, axes = plt.subplots(2, 4 if has_rank else 3, figsize=(20 if has_rank else 15, 8.5))
    ax = axes.flat
    ax[0].plot(x, [r["total_loss"] for r in rows], color="#222222")
    ax[0].set_title("Total training objective")
    ax[0].set_ylabel("Prediction + weighted SIGReg")
    ax[1].plot(x, [r["prediction_loss"] for r in rows], label="Prediction", color=COLORS[0])
    ax[1].plot(x, [r["weighted_sigreg_loss"] for r in rows], label="Weighted SIGReg", color=COLORS[1])
    ax[1].set_title("Objective contributions")
    ax[1].set_ylabel("Loss")
    ax[1].legend(fontsize=9)
    ax[2].plot(x, [r["sigreg_discrepancy"] for r in rows], color="#8452a0")
    ax[2].set_title("SIGReg discrepancy (no batch multiplier)")
    ax[2].set_ylabel("Unweighted discrepancy")
    for k, color in zip((1,2,3), COLORS):
        ax[3].plot(x, [r[f"prediction_horizon_{k}"] for r in rows], color=color, label=f"Horizon {k}")
    ax[3].set_title("Prediction at each horizon")
    ax[3].set_ylabel("Mean squared error")
    ax[3].legend(fontsize=9)
    ax[4].plot(x, [r["latent_avg_std"] for r in rows], color=COLORS[0])
    ax[4].axhline(1, color="gray", linestyle="--", linewidth=1, label="Standard-normal scale")
    ax[4].set_title("Training latent spread")
    ax[4].set_ylabel("Mean per-dimension standard deviation")
    ax[4].legend(fontsize=8)
    ax[5].plot(x, [r["latent_mean_norm"] for r in rows], color=COLORS[2])
    ax[5].set_title("Training latent mean")
    ax[5].set_ylabel("Norm of the batch mean")
    if has_rank:
        rank = [row for row in probes if row.get("latent_effective_rank") not in (None, "")]
        ax[6].plot([r["processed_windows"] for r in rank],
                   [r["latent_effective_rank"] for r in rank], marker="o", color="#8452a0")
        ax[6].set_title("Training-pool effective rank")
        ax[6].set_ylabel("Initial-state effective rank (eval mode)")
        ratios = [row for row in probes if row.get("prediction_over_identity") not in (None, "")]
        ax[7].plot([r["processed_windows"] for r in ratios],
                   [r["prediction_over_identity"] for r in ratios], marker="o", color=COLORS[0])
        ax[7].axhline(1, color="gray", linestyle="--", linewidth=1, label="Identity baseline")
        ax[7].set_title("Training-pool prediction / identity")
        ax[7].set_ylabel("MSE ratio (eval mode; log scale)")
        ax[7].legend(fontsize=8)
    style_axes(axes, trial["windows"])
    if has_rank:
        ax[7].set_yscale("log")
        ratio_values = [1., *[r["prediction_over_identity"] for r in ratios]]
        ax[7].set_ylim(min(ratio_values) * .8, max(ratio_values) * 1.2)
    fig.suptitle(f"LR {lr_name(trial['learning_rate'])}  |  Batch {trial['batch_size']}  |  SIGReg weight {trial['sigreg_weight']:g}\n"
                 f"{trial.get('display_scope', 'Training-only pilot')} · seed 42 · {trial['steps']} optimizer updates · {trial['windows']:,} windows", fontsize=15)
    footer = ("Lines: unsmoothed training batches. Markers: recorded training-pool probes in evaluation mode. "
              "Rank uses initial-state embeddings; SIGReg may cover additional horizons."
              if has_rank else "Raw batch measurements; no smoothing or uncertainty bands. Prediction targets and latent scale change during training.")
    fig.text(.5, .015, footer,
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.91))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_aggregate(path, trials, bytrial):
    batches = sorted({trial["batch_size"] for trial in trials})
    lrs = sorted({trial["learning_rate"] for trial in trials})
    weights = sorted({trial["sigreg_weight"] for trial in trials})
    color = dict(zip(lrs, COLORS))
    linestyle = dict(zip(weights, (":", "-", "--")))
    scaled=trials[0]["sigreg_batch_scaling"]
    fields = [("total_loss", "Total objective"), ("prediction_loss", "Prediction MSE sum"),
              ("sigreg_discrepancy", "SIGReg discrepancy (unscaled)"), ("latent_avg_std", "Mean latent std")]
    fig, axes = plt.subplots(4, len(batches), figsize=(5.5*len(batches), 14), squeeze=False)
    for column, batch in enumerate(batches):
        selected = [trial for trial in trials if trial["batch_size"] == batch]
        for trial in selected:
            rows = [row for row in bytrial[trial["trial_id"]] if row["record_type"] == "train_step"]
            for i, (field, _) in enumerate(fields):
                axes[i,column].plot([r["processed_windows"] for r in rows], [r[field] for r in rows],
                                   color=color[trial["learning_rate"]], linestyle=linestyle[trial["sigreg_weight"]], linewidth=1.3)
        axes[0,column].set_title(f"Batch {batch} · {selected[0]['steps']} updates", fontsize=12)
    style_axes(axes, trials[0]["windows"])
    for i, (_, label) in enumerate(fields):
        for axis in axes[i]:
            axis.set_ylabel(label, fontsize=10)
        if i == 3:
            for axis in axes[i]:
                axis.axhline(1, color="gray", linestyle="--", linewidth=.8, alpha=.7)
    convention="batch-scaled historical" if scaled else "unscaled SIGReg"
    fig.suptitle(f"Learning-rate / batch-size / SIGReg sweep ({convention})\n{len(trials)} candidates · identical {trials[0]['windows']:,}-window training exposure · seed 42", fontsize=16, y=.995)
    fig.legend([Line2D([],[],color=color[lr],linewidth=2) for lr in lrs], [lr_name(lr) for lr in lrs],
               title="Learning rate (color)", loc="upper center", bbox_to_anchor=(.27,.952), ncol=3, frameon=False)
    fig.legend([Line2D([],[],color="#333333",linestyle=linestyle[w],linewidth=2) for w in weights], [f"{w:g}" for w in weights],
               title="SIGReg weight (line style)", loc="upper center", bbox_to_anchor=(.73,.952), ncol=3, frameon=False)
    scaling_note="SIGReg panel removes the historical batch multiplier; total objectives remain as logged" if scaled else "SIGReg has no batch-size multiplier"
    fig.text(.5,.012,f"Unsmoothed training curves. Total objectives use different weights; {scaling_note}.\n"
             "Compare prediction together with latent health; learned target geometry changes across trials. No held-out evaluation.",
             ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.89))
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)


def notes(trials, scaled):
    convention = ("Raw SIGReg includes the historical LeWM batch multiplier. These results are historical and do not use the current unscaled objective."
                  if scaled else "Raw SIGReg is the characteristic-function discrepancy with no multiplication by batch size.")
    exposure = ", ".join(f"batch {batch}: {next(t['steps'] for t in trials if t['batch_size']==batch)} updates"
                         for batch in sorted({t['batch_size'] for t in trials}))
    return f"""Curves contain unsmoothed training-batch measurements. Prediction loss sums three horizon MSEs, each averaged over batch and features. {convention} The weighted contribution is computed as `sigreg_weight * raw_sigreg_loss`. The SIGReg figure panel always plots `sigreg_discrepancy`, without the loss weight or any batch multiplier. Historical training rows divide the logged statistic by the candidate batch size; historical probe rows divide by their fixed probe batch size of 32. In current unscaled runs, discrepancy and raw logged SIGReg are identical. Historical total objectives and weighted contributions are preserved exactly as logged, not retrospectively changed. Total objectives with different weights are different objectives. The encoder and detached targets change during training, so raw MSE alone cannot rank candidates reliably.

The CSV includes initial and final 64-window training-pool probes, recorded in evaluation mode, separately from training-batch rows. There is no held-out split. Probe values are not extra training-curve points. Step indices in the source log are zero-based; published optimizer steps are one-based. `scheduler_next_learning_rate` preserves the source's post-scheduler value, not the LR applied to that same update. Blank cells identify measurements that were not recorded; per-step memory and per-step effective rank were not collected. Trial memory peaks include the final diagnostic evaluation.

Every candidate saw the same {trials[0]['windows']:,} training windows ({exposure}); BatchNorm running-statistic warm-up also differs. One seed and one short pass establish early fitting behavior, not converged settings or generalization. The frozen RoBERTa backbone, observation BatchNorm/GELU MLP, action LayerNorm/GELU MLP, and three-step residual predictor match the frozen source. AdamW uses weight decay 0.01, warmup/cosine scheduling, and gradient clipping at 1.0. Input budgets are 510 text tokens / 512 including special tokens, and 32 action tokens. These pilots did not save per-trial model checkpoints.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--results-root",type=Path,default=PROJECT/"results")
    parser.add_argument("--environment",default="alfworld")
    parser.add_argument("--method",default="text-jepa")
    parser.add_argument("--experiment",default="lr_batch_sigreg_sweep")
    parser.add_argument("--batch-sizes",type=int,nargs="+",choices=(32,64),default=[32,64])
    parser.add_argument("--learning-rates",type=float,nargs="+",default=[3e-4,1e-3])
    parser.add_argument("--sigreg-weights",type=float,nargs="+",default=[0.01,0.1])
    args=parser.parse_args()
    for name in (args.environment,args.method,args.experiment):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*",name):
            parser.error(f"Invalid results path component: {name!r}")
    run=args.run_dir.resolve()
    manifest=json.loads((run/"run.json").read_text())
    retired_path=args.results_root/"archive/retired_runs.json"
    retired=json.loads(retired_path.read_text()) if retired_path.exists() else {}
    if str(manifest["job_id"]) in {str(item["job_id"]) for item in retired.get("deleted_work_runs",[])}:
        raise ValueError("This run was explicitly deleted by the user; do not republish it")
    if any(weight < retired.get('minimum_retained_sigreg_weight', 0) for weight in args.sigreg_weights):
        raise ValueError('The user retired all results with SIGReg weight below the retention threshold')
    summary=json.loads((run/"summary.json").read_text())
    assert summary["complete"] and summary["training_only"] and not summary["held_out"]
    trials=read_jsonl(run/"trials.jsonl")
    rawsteps=read_jsonl(run/"steps.jsonl")
    baseline=json.loads((run/"baseline.json").read_text())
    source_trial_count=len(trials)
    source_core=(run/"source/losses/lewm_sigreg.py").read_text()
    scaled=bool(re.search(r"statistic\s*=.*\*\s*proj\.size\(-2\)",source_core))
    if "sigreg_batch_scaling" in summary:
        assert summary["sigreg_batch_scaling"] == scaled, "Scaling metadata disagrees with frozen implementation"
    assert summary["planned_trials"]==summary["successful_trials"]
    assert len(trials)==summary.get("retained_trials",summary["planned_trials"])
    assert len({trial["trial_id"] for trial in trials})==len(trials)
    selected_batches=set(args.batch_sizes)
    selected_lrs=set(args.learning_rates)
    selected_weights=set(args.sigreg_weights)
    trials=[trial for trial in trials if trial["batch_size"] in selected_batches
            and trial["learning_rate"] in selected_lrs and trial["sigreg_weight"] in selected_weights]
    assert {trial["learning_rate"] for trial in trials}==selected_lrs
    assert {trial["sigreg_weight"] for trial in trials}==selected_weights
    assert {trial["batch_size"] for trial in trials}==selected_batches
    selected_ids={trial["trial_id"] for trial in trials}
    rawsteps=[row for row in rawsteps if row["trial_id"] in selected_ids]
    for trial in trials:
        trial["sigreg_batch_scaling"]=scaled
    NOTES=notes(trials,scaled)
    steps=defaultdict(list)
    for row in rawsteps:
        assert all(math.isfinite(v) for v in row.values() if isinstance(v,(float,int)))
        steps[row["trial_id"]].append(row)
    assert set(steps)=={trial["trial_id"] for trial in trials}
    for trial in trials:
        assert trial["status"]=="ok"
        selected=steps[trial["trial_id"]]
        assert [row["step"] for row in selected]==list(range(trial["steps"]))
        assert len(selected)*trial["batch_size"]==trial["windows"]
        for row in selected:
            assert math.isclose(row["train/total_loss"],row["train/pred_loss"]+trial["sigreg_weight"]*row["train/sigreg_loss"],rel_tol=1e-5,abs_tol=1e-6)
    base=args.results_root/args.environment/args.method
    def report_folder(name):
        if (args.environment, args.method) == ('alfworld', 'text-jepa'):
            return result_path(args.results_root, name)
        return base/name
    archive=args.results_root/"archive"/args.environment/args.method/args.experiment
    publication=archive/"publication.json"
    names={trial["trial_id"]:f"{args.experiment}_lr_{lr_name(trial['learning_rate'])}_batch_{trial['batch_size']}_sigreg_{trial['sigreg_weight']:g}".replace(".","p") for trial in trials}
    existing=json.loads(publication.read_text()) if publication.exists() else None
    identity={"created_utc":manifest["created_utc"], "dataset_sha256":manifest["dataset_sha256"],
              "frozen_source_sha256":manifest["source_sha256"]}
    if existing and (existing["source_run"]!=str(run) or existing.get("source_identity")!=identity):
        raise FileExistsError("Experiment name belongs to a different run; choose a new name")
    for name in [args.experiment,*names.values()]:
        folder=report_folder(name)
        if folder.exists() and not existing:
            raise FileExistsError(f"Unregistered existing experiment: {folder}")
    archive.mkdir(parents=True,exist_ok=True)
    # Preserve previous published artifacts before a same-run refresh.
    for name in [args.experiment,*names.values()]:
        for path in (report_folder(name)).glob("*"):
            if path.is_file():
                backup=archive/"previous"/name/digest(path)/path.name
                backup.parent.mkdir(parents=True,exist_ok=True)
                if not backup.exists(): shutil.copy2(path,backup)
    aggregate=[]
    bytrial={}
    published=[]
    for trial in sorted(trials,key=lambda r:(r["learning_rate"],r["batch_size"],r["sigreg_weight"])):
        folder=report_folder(names[trial["trial_id"]])
        folder.mkdir(parents=True,exist_ok=True)
        records=csv_records(trial,steps[trial["trial_id"]],baseline)
        bytrial[trial["trial_id"]]=records
        aggregate.extend(records)
        write_csv(folder/"metrics.csv",records)
        plot_candidate(folder/"convergence.png",trial,records)
        p=trial["probe"]
        readme=f"""# Text-JEPA pilot: LR {lr_name(trial['learning_rate'])}, batch {trial['batch_size']}, SIGReg {trial['sigreg_weight']:g}

Completed training-only pilot (**{"historical batch-scaled SIGReg" if scaled else "unscaled SIGReg"}**), seed 42: **{trial['steps']} optimizer updates / {trial['windows']:,} training windows**. Job {manifest['job_id']} on {summary['hardware']['gpu']}; float32.

| Final training-pool probe metric | Value |
| --- | ---: |
| Prediction loss (three-horizon sum) | {p['prediction_loss']:.6f} |
| Identity prediction loss | {p['identity_prediction_loss']:.6f} |
| Prediction / identity | {p['prediction_over_identity']:.6f} |
| Error reduction versus identity | {100*(1-p['prediction_over_identity']):.2f}% |
| Error increase with scrambled actions | {100*(sum(p['scramble_mse_per_step'])/sum(p['model_mse_per_step'])-1):.2f}% |
| Raw SIGReg (probe batches of 32) | {p['sigreg_loss']:.6f} |
| Mean latent standard deviation | {p['latent_avg_std']:.6f} |
| Effective rank | {p['effective_rank']:.3f} |

![Training convergence](convergence.png)

[All step/probe metrics](metrics.csv) · [Sweep comparison]({os.path.relpath(report_folder(args.experiment)/'README.md', folder)})

{NOTES}
Original run and frozen source: [{run}]({run}). [Source step logs]({run}/steps.jsonl) · [Final trial records]({run}/trials.jsonl) · [Verification]({run}/verification.json).
"""
        (folder/"README.md").write_text(readme)
        published.append({"trial_id":trial["trial_id"],"experiment":names[trial["trial_id"]],"train_steps":trial["steps"],"csv_rows":len(records)})
        print(f"Published {trial['trial_id']}",flush=True)
    folder=report_folder(args.experiment)
    folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/"metrics.csv",aggregate)
    plot_aggregate(folder/"convergence.png",trials,bytrial)
    table=[]
    for trial in sorted(trials,key=lambda r:r['probe']['prediction_over_identity']):
        p=trial['probe']
        table.append(f"| [{lr_name(trial['learning_rate'])}]({os.path.relpath(report_folder(names[trial['trial_id']])/'README.md', folder)}) | {trial['batch_size']} | {trial['sigreg_weight']:g} | {p['prediction_over_identity']:.3f} | {p['latent_avg_std']:.3f} | {p['effective_rank']:.2f} | {100*(sum(p['scramble_mse_per_step'])/sum(p['model_mse_per_step'])-1):.2f}% |")
    (folder/'README.md').write_text(f"""# Text-JEPA learning-rate / batch-size / SIGReg sweep

**{len(trials)} completed training-only candidates** ({"historical batch-scaled SIGReg" if scaled else "unscaled SIGReg"}), seed 42, job {manifest['job_id']}. Each candidate saw the same 1,024 windows drawn from 256 official training trajectories; 64 of these windows form the diagnostic probe. No validation/test episodes or held-out split were used. There are **{len(rawsteps):,} optimizer updates** in the original logs.

![All candidate loss curves](convergence.png)

[All steps and probe scores](metrics.csv). Click a learning rate below to open that candidate's six-panel curves and metrics.

| Learning rate / candidate | Batch | SIGReg weight | Prediction / identity ↓ | Latent std | Effective rank | Scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""+'\n'.join(table)+f"""

Within this published subset, the strongest prediction/identity ratio is {min(trials,key=lambda t:t['probe']['prediction_over_identity'])['trial_id']}. This is a short training-only comparison, not a converged or held-out selection. {"These batch-scaled results are historical and must not be used as a recommendation for the current unscaled loss." if scaled else "Inspect action scrambling and latent spread/effective rank alongside prediction error before choosing settings."} Batch 16 is retired and excluded from this catalog. Raw minimum MSE alone can favor smaller latent spread and is insufficient for selection. At equal window exposure, larger batches receive fewer optimizer updates.


{NOTES}
Original run: [{run}]({run}). [Source logs]({run}/steps.jsonl) · [Final analysis]({run}/analysis.json) · [Verification]({run}/verification.json). Large artifacts and frozen source remain at their original work paths.
""")
    index=args.results_root/'README.md'
    convention="historical batch-scaled" if scaled else "unscaled SIGReg"
    entry=f"- [ALFWorld / Text-JEPA: {convention} sweep]({report_folder(args.experiment).relative_to(args.results_root).as_posix()}/README.md) — {len(trials)} candidates, batches {sorted(selected_batches)}, with per-candidate curves and raw metrics.\n"
    current=index.read_text() if index.exists() else '# Experiment results\n\n'
    target=f"({report_folder(args.experiment).relative_to(args.results_root).as_posix()}/README.md)"
    current="\n".join(line for line in current.splitlines() if target not in line)+"\n"
    index.write_text(current+entry)
    shutil.copy2(Path(__file__),archive/'publish_training_pilot.py')
    shutil.copy2(Path(__file__).with_name('results_paths.py'), archive/'results_paths.py')
    shutil.copy2(PROJECT/"requirements-results.txt",archive/"requirements-results.txt")
    record={"published_utc":datetime.now(timezone.utc).isoformat(),"source_run":str(run),"source_identity":identity,"job_id":manifest['job_id'],
            "sigreg_batch_scaling":scaled,"batch_sizes":sorted(selected_batches),
            "learning_rates":sorted(selected_lrs),"sigreg_weights":sorted(selected_weights),
            "original_executed_trial_count":summary["planned_trials"],"source_trial_count":source_trial_count,
            "excluded_trial_count":source_trial_count-len(trials),"matplotlib_version":matplotlib.__version__,"source_sha256":{name:digest(run/name) for name in ('run.json','summary.json','steps.jsonl','trials.jsonl','baseline.json','verification.json')},
            "candidates":published,"training_step_rows":len(rawsteps),"probe_rows":2*len(trials),"aggregate_csv_rows":len(aggregate),
            "optimizer_step_base":1,"source_step_index_base":0,"smoothing":"none","x_axis":"processed training windows",
            "script_sha256":digest(Path(__file__)),"published_sha256":{str(path.relative_to(args.results_root)):digest(path) for name in [args.experiment,*names.values()] for path in (report_folder(name)).iterdir() if path.is_file()}}
    publication.write_text(json.dumps(record,indent=2)+'\n')
    print(f"Published {len(trials)} candidate figures and aggregate comparison: {folder}")


if __name__=='__main__':
    main()
