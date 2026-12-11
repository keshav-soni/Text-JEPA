"""Greedy history-only ALFWorld forecasts. Save complete horizon layers for restart and pairing."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from importlib.metadata import version
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generative_alfworld import (
    BASE,
    DATA,
    RUN,
    Chat,
    demonstrations,
    environment_name,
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


def prompt_digest(token_ids):
    return hashlib.sha256(np.asarray(token_ids,dtype='<i4').tobytes()).digest()


@torch.inference_mode()
def generate(model, tok, prompts, cap, batch_size, groups=None):
    order = sorted(range(len(prompts)), key=lambda i: (groups[i] if groups else 0, len(prompts[i])))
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


def vllm_generator(model_path, tok, batch_size):
    """Use the existing Qwen token sequences, greedy stop IDs, and text decoding."""
    from vllm import LLM, SamplingParams

    engine = LLM(model=str(model_path), dtype="bfloat16", tensor_parallel_size=1,
                 enable_prefix_caching=True, max_num_seqs=batch_size,
                 max_num_batched_tokens=8192, gpu_memory_utilization=0.85,
                 enforce_eager=True, seed=42)
    eos = json.loads((model_path / "generation_config.json").read_text())["eos_token_id"]
    stops = set(eos if isinstance(eos, list) else [eos])

    def run(prompts, cap, groups=None):
        if not prompts:
            return []
        settings = SamplingParams(temperature=0, max_tokens=cap, stop_token_ids=sorted(stops),
                                  detokenize=False)
        output = engine.generate([{"prompt_token_ids": ids} for ids in prompts],
                                 settings, use_tqdm=False)
        assert len(output) == len(prompts)
        decoded = []
        for ids, request in zip(prompts, output, strict=True):
            assert list(request.prompt_token_ids) == ids
            answer, = request.outputs
            if answer.finish_reason not in ("stop", "length"):
                raise ValueError(f"Incomplete forecast: {answer.finish_reason}")
            tokens = list(answer.token_ids)
            if tokens and tokens[-1] in stops:
                tokens.pop()
            text = tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            decoded.append((text, answer.finish_reason == "stop"))
        return decoded

    return run


def main(args):
    data = episodes(args.data)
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
        dataset=digest(args.data / "manifest.json"),
        source=[
            digest(__file__),
            digest(Path(__file__).with_name("generative_alfworld.py")),
        ],
    )
    if args.backend == "vllm":
        config["backend"] = {"name": "vllm", "version": version("vllm")}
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
        manifest = json.loads((args.data / "manifest.json").read_text())
        chat = Chat(tok, demos, environment_name(manifest))
        if args.backend == "vllm":
            generate_prompts = vllm_generator(args.model, tok, args.batch_size)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, local_files_only=True
            ).cuda().eval()
            generate_prompts = partial(generate, model, tok, batch_size=args.batch_size)
    histories = {}
    memo = {}
    reuse_prefix = not args.lookup and manifest.get('environment') in ('scienceworld', 'babyai')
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
        fingerprints = [prompt_digest(histories[k]) for k in keys] if reuse_prefix else []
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
                # ScienceWorld's look commands typically return long room descriptions.
                # Grouping by the supplied command reduces padding during greedy decoding.
                if reuse_prefix:
                    # Greedy outputs for token-identical prefixes are reusable across starts and horizons.
                    missing = {fp:k for fp,k in zip(fingerprints,keys,strict=True) if fp not in memo}
                    groups = [traces[t].actions[s+h-1].startswith(('look','inventory')) for t,s in missing.values()]
                    values = generate_prompts([histories[k] for k in missing.values()],args.cap,groups=groups)
                    memo.update(zip(missing,values,strict=True))
                    outputs = [memo[fp] for fp in fingerprints]
                    print(f'horizon {h}: generated {len(missing)} unique new prefixes',flush=True)
                else:
                    outputs = generate_prompts([histories[k] for k in keys],args.cap)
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
            if reuse_prefix:
                for fp,r in zip(fingerprints,records,strict=True):
                    memo[fp]=(r['prediction'],r['terminated'])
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
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--model", type=Path, default=BASE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=("transformers", "vllm"), default="transformers")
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
