"""Greedy history-only ALFWorld forecasts. Save complete horizon layers for restart and pairing."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generative_alfworld import (
    BASE,
    DATA,
    RUN,
    Chat,
    demonstrations,
    episodes,
    run_config,
    sample_games,
)
from state_probe_common import digest, save


def weight_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


@torch.inference_mode()
def generate(model, tok, prompts, cap, batch_size):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    output = [None] * len(order)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, (tuple, list)) else [eos])

    def decode_batch(ids):
        tokens = tok.pad(
            {"input_ids": [prompts[i] for i in ids]}, padding=True, return_tensors="pt"
        ).to("cuda")
        width = tokens.input_ids.shape[1]
        if width + cap > model.config.max_position_embeddings:
            raise ValueError("History exceeds Qwen context budget")
        sequences = (
            model.generate(
                **tokens,
                do_sample=False,
                max_new_tokens=cap,
                pad_token_id=tok.pad_token_id,
            )
            .cpu()
            .tolist()
        )
        for idx, sequence in zip(ids, sequences, strict=True):
            new = sequence[width:]
            stop = next((i for i, token in enumerate(new) if token in stops), len(new))
            terminated = stop < len(new)
            if terminated:
                new = new[:stop]
            output[idx] = (
                tok.decode(
                    new, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
                terminated,
            )

    pos = 0
    while pos < len(order):
        ids = order[pos : pos + batch_size]
        try:
            decode_batch(ids)
        except torch.OutOfMemoryError:
            if len(ids) == 1:
                raise
        else:
            pos += len(ids)
            continue
        torch.cuda.empty_cache()
        batch_size = max(1, len(ids) // 2)
        print(f"Retrying generation with a batch of {batch_size}", flush=True)
    return output


def main(args):
    data = episodes()
    traces = data[args.split]
    tids = sample_games(traces, args.games_per_type, args.panel_seed)
    demos = demonstrations(data["train"], args.shots, args.demo_seed)
    config = dict(
        split=args.split,
        trajectory_ids=tids,
        demo_ids=[e.tid for e in demos],
        model=str(args.model.resolve()),
        lookup=args.lookup,
        cap=args.cap,
        batch_size=args.batch_size,
        horizon=args.horizon,
        dataset=digest(DATA / "manifest.json"),
        source=[
            digest(__file__),
            digest(Path(__file__).with_name("generative_alfworld.py")),
        ],
    )
    if not args.lookup:
        config["weights"] = {
            p.name: weight_digest(p) for p in sorted(args.model.glob("*.safetensors"))
        }
        if not config["weights"]:
            raise FileNotFoundError(f"No model weights found at {args.model}")
    run_config(args.out, config)
    if args.lookup:
        counts, global_counts = defaultdict(Counter), Counter()
        for ep in data["train"].values():
            for act, obs in zip(ep.actions, ep.observations[1:], strict=True):
                counts[act][obs] += 1
                global_counts[obs] += 1
        modes = {act: freq.most_common(1)[0][0] for act, freq in counts.items()}
        fallback = global_counts.most_common(1)[0][0]
    else:
        tok = AutoTokenizer.from_pretrained(
            BASE, local_files_only=True, padding_side="left"
        )
        chat = Chat(tok, demos)
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, local_files_only=True
            )
            .cuda()
            .eval()
        )
    histories = {}
    for h in range(1, args.horizon + 1):
        keys = [
            (tid, s) for tid in tids for s in range(len(traces[tid].actions) - h + 1)
        ]
        path = args.out / f"horizon_{h:02d}.jsonl.gz"
        if not args.lookup:
            for tid, s in keys:
                ep = traces[tid]
                if h == 1:
                    histories[tid, s] = chat.prefix(ep, s)
                else:
                    histories[tid, s].extend(
                        chat.user("Action: " + ep.actions[s + h - 1], False)
                    )
        if path.exists():
            with gzip.open(path, "rt") as stream:
                records = list(map(json.loads, stream))
            assert [(r["trajectory_id"], r["start"]) for r in records] == keys
        else:
            if args.lookup:
                outputs = [
                    (modes.get(traces[tid].actions[s + h - 1], fallback), True)
                    for tid, s in keys
                ]
            else:
                outputs = generate(
                    model, tok, [histories[k] for k in keys], args.cap, args.batch_size
                )
            records = [
                dict(
                    trajectory_id=tid,
                    start=s,
                    end=s + h,
                    horizon=h,
                    prediction=pred,
                    terminated=done,
                )
                for (tid, s), (pred, done) in zip(keys, outputs, strict=True)
            ]
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as stream:
                for r in records:
                    stream.write(json.dumps(r) + "\n")
            tmp.replace(path)
        if not args.lookup:
            for k, r in zip(keys, records, strict=True):
                histories[k].extend(chat.answer(r["prediction"]) + chat.newline)
        print(f"horizon {h}: {len(keys)} forecasts", flush=True)
    save(
        args.out / "complete.json",
        dict(
            horizons=args.horizon,
            trajectories=len(tids),
            games=len({traces[t].game for t in tids}),
            files={
                p.name: digest(p) for p in sorted(args.out.glob("horizon_*.jsonl.gz"))
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=BASE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lookup", action="store_true")
    p.add_argument("--shots", type=int, default=0)
    p.add_argument("--demo-seed", type=int, default=42)
    p.add_argument("--panel-seed", type=int, default=42)
    p.add_argument("--games-per-type", type=int, default=0)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--cap", type=int, default=387)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--horizon", type=int, choices=range(1, 11), default=10)
    main(p.parse_args())
