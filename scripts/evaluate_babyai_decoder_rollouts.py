"""Decode matched open-loop forecasts on BabyAI test (ALFWorld-style).

Mirrors scripts/evaluate_decoder_rollouts.py:
- one task/window row per (endpoint, task, horizon)
- three methods: encoded / rollout / persistence
- reuse current-state test_predictions for identical (prompt, latent) keys
- generate each unique key once
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from decoder_task_io import rows
from infer_decoder_tasks import task_prompt
from observation_decoder import INSTRUCTION, StateToken, seed
from models.text_jepa import TextJEPA
from state_probe_common import digest, save

DATA = ROOT / "data/decoder_tasks/babyai"
VIEWS = ROOT / "runs/babyai_decoder_views"
DECODER = ROOT / "runs/babyai_mixed_decoder_3k"
WORLD = ROOT / "runs/babyai_world_model_v3"
CHECKPOINT = WORLD / "checkpoints/step_006000.pt"
PRIOR = DECODER / "test_predictions.jsonl"
PRIOR_META = DECODER / "test_predictions.meta.json"
RESULTS = ROOT / "results/babyai/text-jepa/decoder_tasks"
METHODS = ("encoded", "rollout", "persistence")
MAX_HORIZON = 3


def load(path: Path):
    return json.loads(path.read_text())


def test_frames():
    traces = defaultdict(list)
    for frame in rows(DATA / "frames.jsonl.gz"):
        if frame["split"] == "test":
            trace = traces[frame["trajectory_id"]]
            assert frame["timestep"] == len(trace)
            trace.append(frame)
    return traces


def rollout_states(traces, world_meta, checkpoint):
    model = TextJEPA(model_name=world_meta["backbone"], **world_meta["model"]).cuda().eval()
    model.encoders.action_head.load_state_dict(checkpoint["modules"]["action"])
    model.predictor.load_state_dict(checkpoint["modules"]["predictor"])
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(world_meta["backbone"], local_files_only=True)
    frames = [f for trace in traces.values() for f in trace]
    commands = sorted({f["action"] for f in frames if f["action"] is not None})
    vectors = {}
    for i in range(0, len(commands), 128):
        batch = commands[i : i + 128]
        tokens = tokenizer(
            batch, padding=True, truncation=True, max_length=32, return_tensors="pt"
        ).to("cuda")
        vectors.update(
            zip(
                batch,
                model.encoders.encode_action(tokens.input_ids, tokens.attention_mask),
                strict=True,
            )
        )
    table = np.load(VIEWS / "current.npy", mmap_mode="r")
    z = {(f["current"], 0): torch.tensor(table[f["current"]]) for f in frames}
    for h in range(1, MAX_HORIZON + 1):
        pairs = [
            (start["current"], end["action"])
            for trace in traces.values()
            for start, end in zip(trace[:-h], trace[h - 1 : -1], strict=True)
        ]
        if not pairs:
            break
        previous = torch.stack([z[i, h - 1] for i, _ in pairs]).cuda()
        actions = torch.stack([vectors[action] for _, action in pairs])
        forecast = model.predictor(previous, actions).cpu()
        assert torch.isfinite(forecast).all()
        z.update({(i, h): v for (i, _), v in zip(pairs, forecast, strict=True)})
    return z


def assignments(traces, tasks):
    for tid, trace in traces.items():
        for t, endpoint in enumerate(trace):
            items = [
                dict(task="reconstruction", prompt=INSTRUCTION, answers=[endpoint["obs"]]),
                *tasks[tid, t],
            ]
            for h in range(min(t, MAX_HORIZON) + 1):
                s = t - h
                start = trace[s]["current"]
                direct = (endpoint["current"], 0)
                for item in items:
                    states = [(direct,), ((start, h),), ((start, 0),)]
                    if item["task"] == "inverse":
                        previous = (trace[t - 1]["current"], 0)
                        assert item["answers"] == [trace[t - 1]["action"]]
                        if h:
                            states = [
                                (previous, direct),
                                ((start, h - 1), (start, h)),
                                ((start, 0), (start, 0)),
                            ]
                        else:
                            states = [(previous, direct)] * 3
                    keys = [(item["prompt"], inputs) for inputs in states]
                    yield (
                        dict(
                            trajectory_id=tid,
                            game=endpoint["game"],
                            start=s,
                            end=t,
                            horizon=h,
                            task=item["task"],
                            prompt=item["prompt"],
                            answers=item["answers"],
                        ),
                        keys,
                    )


@torch.inference_mode()
def evaluate(args):
    seed()
    decoder = Path(args.decoder)
    prior_path = decoder / "test_predictions.jsonl"
    prior_meta = decoder / "test_predictions.meta.json"
    recipe = load(decoder / "run.json")
    vm = load(VIEWS / "manifest.json")
    dm = load(DATA / "manifest.json")
    prior = load(prior_meta)
    world = load(WORLD / "run.json")
    assert digest(DATA / "manifest.json") == recipe["dataset_manifest_sha256"] == vm[
        "dataset_manifest_sha256"
    ]
    assert digest(VIEWS / "manifest.json") == recipe["state_manifest_sha256"]
    assert digest(VIEWS / "current.npy") == vm["sha256"]["current.npy"]
    assert digest(decoder / "projection.pt") == prior["projection_sha256"]
    assert digest(prior_path) == prior["predictions_sha256"]
    assert Path(recipe["qwen_path"]).name == prior["qwen_snapshot"]
    for name in ["frames.jsonl.gz", "state_test.jsonl.gz", "inverse_test.jsonl.gz"]:
        assert digest(DATA / name) == dm["sha256"][name]

    traces = test_frames()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    z = rollout_states(traces, world, checkpoint)

    prior_gen = {
        r["id"]: r for r in map(json.loads, prior_path.read_text().splitlines())
    }
    tasks = defaultdict(list)
    predictions = {}
    for family in ("state", "inverse"):
        for r in rows(DATA / f"{family}_test.jsonl.gz"):
            trace, t = traces[r["trajectory_id"]], r["timestep"]
            inputs = r["inputs"]
            assert all(v["view"] == "current" for v in inputs)
            assert [v["row"] for v in inputs] == [
                f["current"] for f in trace[t + 1 - len(inputs) : t + 1]
            ]
            key = (r["prompt"], tuple((v["row"], 0) for v in inputs))
            pred = prior_gen[r["id"]]
            predictions[key] = (pred["prediction"], pred["terminated"])
            tasks[r["trajectory_id"], t].append(
                dict(task=r["task"], prompt=r["prompt"], answers=r["answers"])
            )
    assert len(prior_gen) == len(predictions) == prior["rows"]

    examples = list(assignments(traces, tasks))
    jobs = {}
    for row, keys in examples:
        for key in keys:
            if key not in predictions:
                jobs.setdefault(key, row["task"])

    tok = AutoTokenizer.from_pretrained(
        recipe["qwen_path"], local_files_only=True, padding_side="left"
    )
    llm = AutoModelForCausalLM.from_pretrained(
        recipe["qwen_path"], dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    weights = torch.load(decoder / "projection.pt", map_location="cpu", weights_only=True)
    adapter = StateToken(weights["mean"], weights["std"]).cuda().eval()
    adapter.load_state_dict(weights)
    (marker,) = tok.encode("<|vision_pad|>", add_special_tokens=False)
    prompt_ids = {}
    print(
        f"{len(traces)} trajectories, {len(examples)} task/window pairs, "
        f"{len(jobs)} new generations",
        flush=True,
    )

    for kind in sorted(set(jobs.values())):
        pending = [key for key, task in jobs.items() if task == kind]
        for i in range(0, len(pending), args.batch_size):
            batch = pending[i : i + args.batch_size]
            ids = []
            vectors = []
            for question, states in batch:
                pk = (question, len(states))
                if pk not in prompt_ids:
                    prompt_ids[pk] = tok.apply_chat_template(
                        [dict(role="user", content=task_prompt(*pk))],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                        return_dict=False,
                    )
                ids.append(prompt_ids[pk])
                vectors.extend(z[state] for state in states)
            tokens = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(
                "cuda"
            )
            embeds = llm.get_input_embeddings()(tokens.input_ids).clone()
            embeds[tokens.input_ids == marker] = adapter(
                torch.stack(vectors).cuda()
            )[:, 0].to(embeds.dtype)
            reconstruction = kind == "reconstruction"
            limit = 256 if reconstruction else prior["max_new_tokens"]
            generated = llm.generate(
                inputs_embeds=embeds,
                attention_mask=tokens.attention_mask,
                do_sample=False,
                use_cache=True,
                max_new_tokens=limit,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            ).tolist()
            for key, output in zip(batch, generated, strict=True):
                terminated = tok.eos_token_id in output
                if terminated:
                    output = output[: output.index(tok.eos_token_id)]
                value = tok.decode(
                    output,
                    skip_special_tokens=not reconstruction,
                    clean_up_tokenization_spaces=False,
                )
                predictions[key] = (
                    value if reconstruction else value.strip(),
                    terminated,
                )
            if i % (10 * args.batch_size) == 0 or i + len(batch) == len(pending):
                print(f"{kind} {i + len(batch)}/{len(pending)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "predictions.jsonl.gz"
    if path.exists():
        raise FileExistsError(path)
    temp = args.out / "predictions.partial.gz"
    with gzip.open(temp, "wt", compresslevel=6) as stream:
        for row, keys in examples:
            row["predictions"] = {
                method: dict(text=predictions[k][0], terminated=predictions[k][1])
                for method, k in zip(METHODS, keys, strict=True)
            }
            stream.write(json.dumps(row) + "\n")
    temp.replace(path)
    save(
        args.out / "provenance.json",
        dict(
            split="test",
            games=len(traces),
            horizons=list(range(MAX_HORIZON + 1)),
            task_windows=len(examples),
            new_generations=len(jobs),
            direct_qa_generations=len(prior_gen),
            batch_size=args.batch_size,
            projection_sha256=prior["projection_sha256"],
            dynamics_checkpoint_sha256=digest(CHECKPOINT),
            dataset_sha256=recipe["dataset_manifest_sha256"],
            state_manifest_sha256=recipe["state_manifest_sha256"],
            direct_predictions_sha256=prior["predictions_sha256"],
            qwen_snapshot=prior["qwen_snapshot"],
            decoding="greedy",
            reconstruction_token_cap=256,
            qa_token_cap=prior["max_new_tokens"],
            source_sha256=digest(Path(__file__)),
            predictions_sha256=digest(path),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decoder",
        type=Path,
        default=ROOT / "runs/babyai_mixed_decoder_3k",
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "heldout_rollouts_3k")
    parser.add_argument("--batch-size", type=int, default=64)
    evaluate(parser.parse_args())
