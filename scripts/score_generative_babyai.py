"""Join BabyAI generative forecasts and shared QA predictions to the latent test panel."""
import argparse
import gzip
import json
from pathlib import Path

from decoder_task_io import rows
from generative_alfworld import BASE, ROOT, demonstrations, episodes
from score_babyai_decoder_rollouts import plot, scores
from state_probe_common import digest, save

VARIANTS = ("sft", "zero_shot", "three_shot")


def load(path):
    return json.loads(path.read_text())


def read_variant(run, variant, bundle, traces, reference):
    directory = run / variant
    forecasts = directory / "test"
    reader = directory / "reader_shared"
    cfg, completion = load(forecasts / "config.json"), load(forecasts / "complete.json")
    rc = load(reader / "config.json")
    shas = load(reader / "complete.json")
    assert cfg["split"] == "test" and cfg["horizon"] == completion["horizons"] == 10
    assert not cfg["lookup"] and cfg["cap"] == load(reference / "provenance.json")["reconstruction_token_cap"]
    assert cfg["dataset"] == rc["dataset_manifest_sha256"] == digest(bundle / "manifest.json")
    assert set(cfg["trajectory_ids"]) == set(traces["test"])
    assert rc["reference_sha256"] == digest(reference / "provenance.json")
    assert rc["projection_sha256"] == load(reference / "provenance.json")["projection_sha256"]
    assert rc["forecast_config_sha256"] == digest(forecasts / "config.json")
    assert rc["forecasts_sha256"] == digest(forecasts / "complete.json")
    model = run / "sft/epoch_5" if variant == "sft" else BASE
    assert Path(cfg["model"]).resolve() == model.resolve()
    demos = demonstrations(traces["train"], 3 if variant == "three_shot" else 0, 42)
    assert cfg["demo_ids"] == [e.tid for e in demos]
    answers = {}
    for h in range(1, 11):
        filename = f"horizon_{h:02d}.jsonl.gz"
        assert digest(forecasts / filename) == completion["files"][filename]
        assert digest(reader / filename) == shas[filename]
        for family, path in (("observation", forecasts / filename), ("qa", reader / filename)):
            for r in rows(path):
                key = (r["trajectory_id"], r["start"], r["end"], r.get("task", "reconstruction"))
                assert key not in answers and r["end"] - r["start"] == h
                answers[key] = (dict(text=r["prediction"], terminated=r["terminated"])
                                if family == "observation" else r["prediction"])
    provenance = dict(weights=cfg["weights"], demonstrations=cfg["demo_ids"],
                      forecast_config_sha256=digest(forecasts / "config.json"),
                      forecasts_sha256=digest(forecasts / "complete.json"),
                      reader_config_sha256=digest(reader / "config.json"),
                      readout_files_sha256=digest(reader / "complete.json"))
    return answers, provenance


def report(out, stats, windows):
    values = {(r["horizon"], r["task"], r["metric"]): r for r in stats}
    tasks = [
        ("reconstruction", "Observation, word F1", "word_f1"),
        ("front_tile", "Front tile", "exact_match"),
        ("last_sighting_recency", "Last-sighting recency", "exact_match"),
        ("remembered_landmark_position", "Remembered landmark position", "exact_match"),
        ("relative_heading", "Heading from episode start", "exact_match"),
        ("inverse", "Inverse action", "exact_match"),
    ]
    train = load(out / "training.json")
    lines = [
        "# BabyAI generative world models", "",
        "All three Qwen3-4B generators forecast the next observation from the public goal, interaction history, "
        "and recorded action. Zero-shot uses the base model. Three-shot adds three complete, fixed training "
        "episodes sampled with seed 42. SFT trains all model parameters using next-observation tokens and EOS as targets.",
        "",
        "## Three-step test results", "",
        f"Each row uses the same {len(windows[3]):,} windows from the original 500 held-out episodes. "
        "Observations use whitespace word F1. All five question-answer tasks use exact match. "
        "The last column compares SFT with the latent forecast using 2,000 paired resamples of whole episodes.",
        "",
        "| Task | Unchanged start | Latent WM | Zero-shot | Three-shot | SFT | SFT minus latent, pp [95% interval] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, name, metric in tasks:
        r = values[3, task, metric]
        cells = " | ".join(f"{r[k]:.1%}" for k in ("persistence", "rollout", "zero_shot", "three_shot", "sft"))
        lines.append(f"| {name} | {cells} | {r['sft_minus_rollout_pp']:+.1f} "
                     f"[{r['sft_vs_rollout_low95_pp']:+.1f}, {r['sft_vs_rollout_high95_pp']:+.1f}] |")
    lines += ["", "![Test scores across ten forecast horizons](scores_by_horizon.png)", "",
              "## Landmark memory", "",
              "The following three-step windows query an out-of-view landmark last seen by the forecast start.",
              "", "| Task | Windows | Latent WM | Zero-shot | Three-shot | SFT |", "|---|---:|---:|---:|---:|"]
    for task, name, _ in tasks[2:4]:
        r = values[3, task, "hidden_seen_by_origin"]
        cells = " | ".join(f"{r[k]:.1%}" for k in ("rollout", "zero_shot", "three_shot", "sft"))
        lines.append(f"| {name} | {r['n']:,} | {cells} |")
    lines += ["", "## Protocol", "",
              "At each start the model sees the genuine history. Each subsequent action is followed by the model's "
              "own generated observation. Greedy decoding uses the projection evaluation's 256-token observation cap. "
              "Observation scores use the generated text directly. For QA the frozen BabyAI ModernBERT mean encoder "
              "embeds the generated history using its 512-token context. The existing frozen projection and base Qwen "
              "then answer the original endpoint question with a 16-token cap. Inverse action receives two successive "
              "states. The executed action is supplied during forecasting.",
              "",
              f"The evaluation contains {sum(len(v) for h,v in windows.items() if h):,} positive-horizon forecast windows. "
              "At horizon zero the observation is supplied verbatim, and QA reuses the encoded-current prediction.",
              "",
              f"SFT used five complete passes over {train['train_episodes']:,} episodes and "
              f"{train['recipe']['transitions_per_epoch']:,} transitions per pass. Batch size was 128 episodes "
              "with microbatches of two. The epoch-five checkpoint was fixed before test evaluation. "
              f"The {train['dev_diagnostic_episodes']}-episode development diagnostic had token cross-entropy "
              f"{train['initial']['dev_ce']:.3f} at initialization and {train['epochs'][-1]['dev_ce']:.3f} at epoch five.",
              "",
              "[Metrics, counts, slices and paired intervals](metrics.csv) · [Joined predictions](predictions.jsonl.gz) · "
              "[Training metrics](training.json) · [Provenance](provenance.json) · "
              "[Reproduction script](../../../scripts/run_generative_babyai.sh) · "
              "[Projection-decoder reference](../text-jepa/decoder_tasks/README.md)", ""]
    (out / "README.md").write_text("\n".join(lines))


def compare(args):
    traces = episodes(args.bundle)
    prior = load(args.reference / "provenance.json")
    reference = args.reference / "predictions.jsonl.gz"
    assert digest(reference) == prior["predictions_sha256"]
    assert digest(args.bundle / "manifest.json") == prior["dataset_sha256"]
    answers, variants = {}, {}
    for v in VARIANTS:
        answers[v], variants[v] = read_variant(args.run, v, args.bundle, traces, args.reference)
    sft = args.run / "sft"
    config = load(sft / "config.json")
    assert config["dataset"] == prior["dataset_sha256"] and set(config["train_ids"]) == set(traces["train"])
    assert set(config["dev_ids"]) <= set(traces["dev"]) and config["epochs"] == 5
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "predictions.jsonl.gz"
    tmp = raw.with_suffix(".tmp")
    n = 0
    with gzip.open(tmp, "wt", compresslevel=5) as stream:
        for row in rows(reference):
            tid, start, end, task = (row[k] for k in ("trajectory_id", "start", "end", "task"))
            assert end - start == row["horizon"]
            for v in VARIANTS:
                if end > start:
                    pred = answers[v].pop((tid, start, end, task))
                elif task == "reconstruction":
                    pred = dict(text=traces["test"][tid].observations[start], terminated=True)
                else:
                    pred = row["predictions"]["encoded"]
                row["predictions"][v] = pred
            stream.write(json.dumps(row) + "\n")
            n += 1
    assert n == prior["task_windows"] and not any(answers.values())
    tmp.replace(raw)
    save(args.out / "provenance.json", dict(variants=variants, task_windows=n, predictions_sha256=digest(raw),
         reference_sha256=digest(reference), dataset_sha256=config["dataset"], projection_sha256=prior["projection_sha256"],
         sft_config_sha256=digest(sft / "config.json"), score_source_sha256=digest(__file__)))
    save(args.out / "training.json", dict(recipe={k:v for k,v in config.items() if k not in ("train_ids","dev_ids")},
         train_episodes=len(config["train_ids"]), dev_diagnostic_episodes=len(config["dev_ids"]),
         initial=load(sft / "preflight.json"), epochs=[load(sft / f"epoch_{e}/metrics.json") for e in range(1,6)]))
    stats, windows = scores(args.out, VARIANTS)
    plot(args.out, stats, windows, VARIANTS)
    report(args.out, stats, windows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT/"data/decoder_tasks/babyai")
    p.add_argument("--run", type=Path, default=ROOT/"runs/generative_babyai")
    p.add_argument("--reference", type=Path, default=ROOT/"results/babyai/text-jepa/decoder_tasks/heldout_rollouts_3k")
    p.add_argument("--out", type=Path, default=ROOT/"results/babyai/generative_wm")
    compare(p.parse_args())
