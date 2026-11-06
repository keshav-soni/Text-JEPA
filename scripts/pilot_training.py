"""Interactive CUDA profiling and a training-only hyperparameter screen.

Uses train.train_epoch itself for optimizer steps. Every candidate sees the
same ordered 1,024 training windows; diagnostic windows are part of that pool.
This is a fitting/stability screen, not held-out model selection.
"""
import argparse
import csv
from datetime import datetime, timezone
import gc
import itertools
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import sys
import time

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import TrajectoryDataset, TextJEPACollator
from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss
from models.text_jepa import TextJEPA
import train as training
import evaluate as evaluation


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=1080)
    parser.add_argument("--batch-sizes", type=int, nargs="+", choices=(32, 64), default=[32, 64])
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[3e-4, 1e-3])
    parser.add_argument("--sigreg-weights", type=float, nargs="+", default=[1.0, 10.0])
    args = parser.parse_args()
    requested_batches = sorted(set(args.batch_sizes))
    learning_rates = list(dict.fromkeys(args.learning_rates))
    sigreg_weights = list(dict.fromkeys(args.sigreg_weights))
    if any(not math.isfinite(v) or v <= 0 for v in learning_rates) or any(not math.isfinite(v) or v < 0 for v in sigreg_weights):
        parser.error("Learning rates must be positive and SIGReg weights nonnegative, all finite")
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + args.max_seconds
    events = run / "events.jsonl"
    def event(kind, **details):
        value = {"event": kind, "utc": datetime.now(timezone.utc).isoformat(), **details}
        append(events, value)
        save(run / "progress.json", value)
        print(json.dumps(value), flush=True)
    training.tqdm = lambda iterable, **kwargs: iterable
    evaluation.tqdm = lambda iterable, **kwargs: iterable
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires a CUDA GPU inside an interactive allocation")
    torch.set_num_threads(4)
    training.set_seed(42)
    device = torch.device("cuda")
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/baseline_alfworld.yaml").read_text())
    config["model"]["backbone_name"] = str(Path(os.environ["TEXT_JEPA_BACKBONE"]))
    properties = torch.cuda.get_device_properties(0)
    hardware = {"host": socket.gethostname(), "gpu": properties.name,
                "gpu_total_gib": properties.total_memory / 2**30,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "dtype": "float32", "tf32_matmul": torch.backends.cuda.matmul.allow_tf32}
    save(run / "hardware.json", hardware)
    event("setup", sigreg_batch_scaling=False, batch_sizes=requested_batches, learning_rates=learning_rates, sigreg_weights=sigreg_weights, **hardware)
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["backbone_name"], local_files_only=True)
    dataset_path = Path(config["data"]["train_path"])
    if not dataset_path.is_absolute():
        dataset_path = Path(os.environ["TEXT_JEPA_PROJECT"]) / dataset_path
    episodes = [json.loads(line) for line in dataset_path.read_text().splitlines() if line]
    assert all(ep["split"] == ep["official_split"] == "train" for ep in episodes)
    chosen = random.Random(42).sample(episodes, min(256, len(episodes)))
    dataset = TrajectoryDataset(chosen, horizon_k=3, max_tokens=510, tokenizer=tokenizer)
    indices = random.Random(42).sample(range(len(dataset)), min(1024, len(dataset)))
    pool = [dataset[index] for index in indices]
    # Equal exposure and complete batches for every candidate.
    pool = pool[:len(pool) // 64 * 64]
    if len(pool) < 256:
        raise RuntimeError("Not enough real training windows for the planned pilot")
    selection = {"training_only": True, "held_out": False, "episode_ids": [ep["trajectory_id"] for ep in chosen],
                 "dataset_window_indices": indices[:len(pool)], "windows_per_trial": len(pool),
                 "probe_windows": 64, "probe_indices_in_training_pool": list(range(64)),
                 "population_trajectories": len(episodes), "sample_trajectories": len(chosen)}
    save(run / "selection.json", selection)
    collator = TextJEPACollator(tokenizer, max_obs_length=512, max_action_length=32)
    probe_batches = [collator(pool[start:start+32]) for start in range(0, 64, 32)]
    event("data_ready", windows=len(pool), selected_episodes=len(chosen))
    model = TextJEPA(**{key: config["model"][key] for key in ("latent_dim", "action_dim", "hidden_dim", "use_layer_norm")},
                     model_name=config["model"]["backbone_name"]).to(device)
    modules = {"observation": model.encoders.obs_head, "action": model.encoders.action_head, "predictor": model.predictor}
    initial = {name: {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
               for name, module in modules.items()}
    prediction_loss = MultiStepPredictionLoss(gamma=1.0)
    sigreg = SIGRegLoss(num_projections=1024, knots=17).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    def reset():
        model.zero_grad(set_to_none=True)
        for name, module in modules.items():
            module.load_state_dict(initial[name])
        training.set_seed(42)
        gc.collect()
        torch.cuda.empty_cache()
    def optimizer(lr):
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=0.01)
    def one_step(batch, opt, scheduler, weight):
        return training.train_epoch(model, [batch], opt, scheduler, prediction_loss, sigreg,
                                    weight, 1.0, device)
    def evaluate(weight=0.0):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(123)
            metrics = training.evaluate_epoch(model, probe_batches, prediction_loss, sigreg, weight, device)
            diag = evaluation.run_diagnostics(model, probe_batches, 3, device)
        identity = sum(diag["identity_mse_per_step"]) / model.latent_dim
        return {"prediction_loss": metrics["val/pred_loss"], "sigreg_loss": metrics["val/sigreg_loss"],
                "identity_prediction_loss": identity,
                "prediction_over_identity": metrics["val/pred_loss"] / max(identity, 1e-12),
                "model_mse_per_step": [v/model.latent_dim for v in diag["model_mse_per_step"]],
                "scramble_mse_per_step": [v/model.latent_dim for v in diag["scramble_mse_per_step"]],
                "identity_mse_per_step": [v/model.latent_dim for v in diag["identity_mse_per_step"]],
                "latent_avg_std": diag["latent_avg_std"], "latent_min_std": diag["latent_min_std"],
                "latent_mean_norm": diag["latent_mean_norm"], "effective_rank": diag["latent_effective_rank"]}
    baseline_file = run / "baseline.json"
    if not baseline_file.exists():
        save(baseline_file, evaluate())
    event("baseline_ready")

    completed_memory = {row["batch_size"]: row for row in records(run / "memory.jsonl")}
    for batch_size in requested_batches:
        if batch_size in completed_memory:
            if completed_memory[batch_size]["status"] == "oom":
                break
            continue
        reset()
        opt = optimizer(learning_rates[0])
        sample = collator(pool[:batch_size])
        for name in ("obs_0_input_ids", "obs_0_attention_mask", "target_obs_input_ids", "target_obs_attention_mask",
                     "action_input_ids", "action_attention_mask"):
            limit = 32 if name.startswith("action_") else 512
            padding_value = tokenizer.pad_token_id if name.endswith("input_ids") else 0
            sample[name] = F.pad(sample[name], (0, limit-sample[name].shape[-1]), value=padding_value)
        torch.cuda.reset_peak_memory_stats()
        times = []
        row = {"batch_size": batch_size, "observation_tokens": 512, "action_tokens": 32,
               "learning_rate":learning_rates[0], "sigreg_weight":sigreg_weights[0]}
        try:
            for step in range(4):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                metrics = one_step(sample, opt, None, sigreg_weights[0])
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-begin
                if step:
                    times.append(elapsed)
            row.update(status="ok", median_step_seconds=statistics.median(times),
                       windows_per_second=batch_size/statistics.median(times),
                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        except torch.OutOfMemoryError as error:
            row.update(status="oom", error=str(error))
        append(run / "memory.jsonl", row)
        event("memory_probe", **row)
        del opt, sample
        reset()
        if row["status"] == "oom":
            break
    feasible = {row["batch_size"] for row in records(run / "memory.jsonl") if row["status"] == "ok"}
    batches = [batch for batch in requested_batches if batch in feasible]
    if batches != requested_batches:
        raise RuntimeError("A requested batch size failed the memory probe; inspect memory.jsonl before recovery")
    # Start from the existing LR/weight, then expand in both dimensions.
    grid = [{"learning_rate": lr, "batch_size": batch, "sigreg_weight": weight}
            for lr, weight, batch in itertools.product(learning_rates, sigreg_weights, batches)]
    for item in grid:
        item["trial_id"] = f"lr{item['learning_rate']:g}_b{item['batch_size']}_sig{item['sigreg_weight']:g}"
    save(run / "grid.json", grid)
    done = {row["trial_id"] for row in records(run / "trials.jsonl")}
    for item in grid:
        if item["trial_id"] in done:
            continue
        if time.monotonic() > deadline-60:
            event("budget_stop", remaining_trials=len(grid)-len(done))
            break
        reset()
        lr, batch, weight = item["learning_rate"], item["batch_size"], item["sigreg_weight"]
        opt = optimizer(lr)
        steps = len(pool)//batch
        scheduler = get_cosine_schedule_with_warmup(opt, int(steps*0.1), steps)
        times, collations, predictions, penalties = [], [], [], []
        event("trial_start", **item, steps=steps, windows=len(pool))
        torch.cuda.reset_peak_memory_stats()
        trial_start = time.monotonic()
        row = dict(item, windows=len(pool), steps=steps)
        try:
            for step in range(steps):
                before = time.perf_counter()
                sample = collator(pool[step*batch:(step+1)*batch])
                collation = time.perf_counter()-before
                torch.cuda.synchronize()
                begin = time.perf_counter()
                metrics = one_step(sample, opt, scheduler, weight)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-begin
                if not all(math.isfinite(value) for value in metrics.values()):
                    raise FloatingPointError("Nonfinite training metric")
                if step >= 3:
                    times.append(elapsed)
                    collations.append(collation)
                predictions.append(metrics["train/pred_loss"])
                penalties.append(metrics["train/sigreg_loss"])
                append(run / "steps.jsonl", {"trial_id":item["trial_id"], "step":step,
                       "compute_seconds":elapsed, "collation_seconds":collation,
                       "learning_rate":scheduler.get_last_lr()[0], **metrics})
            row.update(status="ok", probe=evaluate(weight),
                       median_step_seconds=statistics.median(times),
                       median_collation_seconds=statistics.median(collations),
                       windows_per_second=batch/statistics.median(times),
                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                       mean_training_prediction_loss=statistics.mean(predictions),
                       mean_training_sigreg_loss=statistics.mean(penalties),
                       final_training_prediction_loss=predictions[-1], final_training_sigreg_loss=penalties[-1])
        except torch.OutOfMemoryError as error:
            row.update(status="oom", error=str(error))
        except FloatingPointError as error:
            row.update(status="nonfinite", error=str(error))
        row["trial_seconds"] = time.monotonic()-trial_start
        append(run / "trials.jsonl", row)
        done.add(item["trial_id"])
        event("trial_complete", **row)
        del opt, scheduler, sample
        reset()
    rows = records(run / "trials.jsonl")
    successful = [row for row in rows if row["status"] == "ok"]
    summary = {"complete":len(done)==len(grid), "planned_trials":len(grid), "finished_trials":len(done),
               "successful_trials":len(successful), "elapsed_seconds":time.monotonic()-started,
               "hardware":hardware, "training_only":True, "held_out":False,
               "windows_per_trial":len(pool), "probe_windows":64,
               "batch_sizes":batches, "learning_rates":learning_rates, "sigreg_weights":sigreg_weights, "sigreg_batch_scaling":False,
               "ranking_note":"In-training-pool diagnostics only; ratios reduce but do not eliminate representation-scale confounding. Inspect latent spread/rank and action scrambling before selecting.",
               "ranked_by_prediction_over_identity":sorted(successful,key=lambda row:row["probe"]["prediction_over_identity"]),
               "pending_trials":[item for item in grid if item["trial_id"] not in done]}
    save(run / "summary.json", summary)
    if rows:
        flat = [{**{k:v for k,v in row.items() if k!='probe'},
                 **{f"probe_{k}":v for k,v in row.get('probe',{}).items() if not isinstance(v,list)}} for row in rows]
        fields = list(dict.fromkeys(key for row in flat for key in row))
        with (run / "trials.csv").open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(flat)
    event("pilot_complete" if summary["complete"] else "pilot_partial",
          finished_trials=len(done),planned_trials=len(grid),summary=str(run/'summary.json'))


if __name__ == '__main__':
    main()
