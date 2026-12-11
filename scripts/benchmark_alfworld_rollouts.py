"""Paired batch-one inference latency of the two deployed ALFWorld world models."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tokenizer_utils import build_history_string
from evaluate_decoder_rollouts import DECODER, DYNAMICS
from generative_alfworld import BASE, RESULT, RUN, Chat, episodes
from infer_decoder_tasks import task_prompt
from models.text_jepa import TextJEPA
from observation_decoder import INSTRUCTION, StateToken
from run_generative_alfworld import generate

OUT = RESULT / "efficiency"
H = 10
N = 24


def timed(fn, *args):
    torch.cuda.synchronize()
    start = perf_counter()
    value = fn(*args)
    torch.cuda.synchronize()
    return value, (perf_counter() - start) * 1000


def pick_windows():
    by_game = defaultdict(list)
    for ep in episodes()["dev"].values():
        if len(ep.actions) >= H:
            by_game[ep.game].append(ep)
    rng = random.Random(42)
    windows = []
    for game in rng.sample(sorted(by_game), N + 1):
        ep = rng.choice(sorted(by_game[game], key=lambda x: x.tid))
        windows.append((ep, rng.randrange(len(ep.actions) - H + 1)))
    return windows


def layout(module):
    return dict(
        parameters=sum(p.numel() for p in module.parameters()),
        weight_bytes=sum(p.numel() * p.element_size() for p in module.parameters()),
    )


def plot_latency(result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    horizons = list(result["horizons"].values())
    projected_file = OUT / "final_token.json"
    if projected_file.exists():
        projected = json.loads(projected_file.read_text())["horizons"]
        horizons = [
            dict(row, final_token_ms=projected[str(h)]["final_token_ms"])
            for h, row in enumerate(horizons, 1)
        ]
    curves = [
        ("sft_ms", "Qwen SFT · every observation", "#a74929", "o", "-"),
        ("all_text_ms", "Text-JEPA · every observation", "#135d9b", "s", "--"),
        ("endpoint_ms", "Text-JEPA · endpoint observation", "#497d76", "D", "-."),
        (
            ("final_token_ms", "Text-JEPA · final input token", "#725b96", "^", ":")
            if projected_file.exists()
            else ("latent_ms", "Text-JEPA · latent state", "#725b96", "^", ":")
        ),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.3), layout="constrained")
    for key, label, color, marker, style in curves:
        ax.plot(
            range(1, H + 1),
            [r[key]["median"] for r in horizons],
            label=label,
            color=color,
            marker=marker,
            ls=style,
            lw=2,
            ms=4,
        )
    ax.set(
        yscale="log",
        xlabel="Environment steps ahead",
        ylabel="Median request latency",
        xticks=range(1, H + 1),
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: f"{value/1000:g} s" if value >= 1000 else f"{value:g} ms"
        )
    )
    ax.grid(axis="y", color="#d6dfe5")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=9
    )
    fig.savefig(OUT / "latency.png", dpi=180)
    plt.close(fig)


class LatentCore:
    def __init__(self):
        dyn = json.loads((DYNAMICS / "run.json").read_text())
        ckpt = torch.load(
            dyn["candidates"]["step_006000"]["checkpoint"],
            map_location="cpu",
            weights_only=False,
        )
        world = TextJEPA(model_name=dyn["backbone"], **dyn["model"]).cuda().eval()
        world.encoders.action_head.load_state_dict(ckpt["modules"]["action"])
        world.predictor.load_state_dict(ckpt["modules"]["predictor"])
        bert_tok = AutoTokenizer.from_pretrained(dyn["backbone"], local_files_only=True)
        self.world = world
        self.tokenizer = bert_tok
        self.history_budget = dyn["max_history_tokens"]

    def encode_start(self, ep, start):
        history = [
            dict(obs=ep.observations[i], action=ep.actions[i] if i < start else None)
            for i in range(start + 1)
        ]
        text = build_history_string(
            ep.goal, history, self.history_budget, self.tokenizer
        )
        batch = self.tokenizer(
            text, truncation=True, max_length=8192, return_tensors="pt"
        ).to("cuda")
        return self.world.encoders.encode_observation(
            batch.input_ids, batch.attention_mask
        )

    def advance(self, z, command):
        batch = self.tokenizer(
            command, truncation=True, max_length=32, return_tensors="pt"
        ).to("cuda")
        action = self.world.encoders.encode_action(
            batch.input_ids, batch.attention_mask
        )
        return self.world.predictor(z, action)


def load_adapter():
    adapter_weights = torch.load(
        DECODER / "projection.pt", map_location="cpu", weights_only=True
    )
    adapter = StateToken(adapter_weights["mean"], adapter_weights["std"]).cuda().eval()
    adapter.load_state_dict(adapter_weights)
    return adapter


@torch.inference_mode()
def main():
    windows = pick_windows()
    core = LatentCore()
    world = core.world
    qtok = AutoTokenizer.from_pretrained(
        BASE, local_files_only=True, padding_side="left"
    )

    def llm(path):
        return (
            AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True
            )
            .cuda()
            .eval()
        )

    decoder = llm(BASE)
    sft = llm(RUN / "sft/epoch_5")
    adapter = load_adapter()
    prompt = qtok.apply_chat_template(
        [dict(role="user", content=task_prompt(INSTRUCTION, 1))],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to("cuda")
    (marker,) = qtok.encode("<|vision_pad|>", add_special_tokens=False)
    rows = []

    def decode(z):
        emb = decoder.get_input_embeddings()(prompt).clone()
        emb[prompt == marker] = adapter(z)[:, 0].to(emb.dtype)
        ids = decoder.generate(
            inputs_embeds=emb,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=387,
            do_sample=False,
            use_cache=True,
            pad_token_id=qtok.pad_token_id,
            eos_token_id=qtok.eos_token_id,
        )[0].tolist()
        text = qtok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return text, len(ids)

    def latent_trial(ep, start):
        z, elapsed = timed(core.encode_start, ep, start)
        outputs, total_read = [], 0.0
        for command in ep.actions[start : start + H]:
            z, step = timed(core.advance, z, command)
            (_, tokens), read = timed(decode, z)
            elapsed += step
            total_read += read
            outputs.append(
                dict(
                    latent_ms=elapsed,
                    endpoint_ms=elapsed + read,
                    all_text_ms=elapsed + total_read,
                    jepa_tokens=tokens,
                )
            )
        return outputs

    def sft_trial(ep, start):
        chat = Chat(qtok)
        ids, elapsed = timed(chat.prefix, ep, start)
        previous = ""
        outputs = []
        for h, command in enumerate(ep.actions[start : start + H]):

            def step():
                if h:
                    ids.extend(chat.answer(previous) + chat.newline)
                    ids.extend(chat.user("Action: " + command, False))
                return generate(sft, qtok, [ids], 387, 1)[0]

            (previous, done), delta = timed(step)
            elapsed += delta
            outputs.append(
                dict(
                    sft_ms=elapsed,
                    sft_tokens=len(qtok.encode(previous, add_special_tokens=False))
                    + int(done),
                )
            )
        return outputs

    for i, (ep, start) in enumerate(windows):
        if i % 2:
            gen = sft_trial(ep, start)
            lat = latent_trial(ep, start)
        else:
            lat = latent_trial(ep, start)
            gen = sft_trial(ep, start)
        if i:  # First game warms both complete pipelines.
            rows.extend(
                dict(trajectory=ep.tid, game=ep.game, start=start, horizon=h, **a, **b)
                for h, (a, b) in enumerate(zip(lat, gen, strict=True), 1)
            )
        print(f"Completed {i} of {N} measured windows", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "latency_windows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        seed=42,
        n=N,
        batch_size=1,
        max_new_tokens=387,
        modules={
            k: layout(m)
            for k, m in dict(
                text_jepa=world, decoder=decoder, adapter=adapter, sft=sft
            ).items()
        },
        horizons={},
    )
    for h in range(1, H + 1):
        selected = [r for r in rows if r["horizon"] == h]
        result["horizons"][h] = {
            k: dict(
                median=np.median([r[k] for r in selected]),
                p90=np.percentile([r[k] for r in selected], 90),
            )
            for k in ["latent_ms", "endpoint_ms", "all_text_ms", "sft_ms"]
        }
    (OUT / "latency.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_latency(result)


@torch.inference_mode()
def benchmark_final_token():
    """Time each horizon as an independent request with exactly one StateToken call."""
    core = LatentCore()
    adapter = load_adapter()
    qwen_width = json.loads((BASE / "config.json").read_text())["hidden_size"]

    def rollout(ep, start, horizon):
        z = core.encode_start(ep, start)
        for command in ep.actions[start : start + horizon]:
            z = core.advance(z, command)
        return z

    def project(z):
        return adapter(z).to(torch.bfloat16)

    rows = []
    for i, (ep, start) in enumerate(pick_windows()):
        horizons = list(range(1, H + 1))
        random.Random(42 + i).shuffle(horizons)
        for h in horizons:
            z, core_ms = timed(rollout, ep, start, h)
            token, projection_ms = timed(project, z)
            assert token.shape == (1, 1, qwen_width) and torch.isfinite(token).all()
            if i:
                rows.append(
                    dict(
                        trajectory=ep.tid,
                        game=ep.game,
                        start=start,
                        horizon=h,
                        core_ms=core_ms,
                        projection_ms=projection_ms,
                        final_token_ms=core_ms + projection_ms,
                    )
                )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "final_token_windows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for h in range(1, H + 1):
        selected = [r for r in rows if r["horizon"] == h]
        summary[h] = {
            key: {
                "median": np.median([r[key] for r in selected]),
                "p90": np.percentile([r[key] for r in selected], 90),
            }
            for key in ("core_ms", "projection_ms", "final_token_ms")
        }
    (OUT / "final_token.json").write_text(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                n=N,
                batch_size=1,
                seed=42,
                torch=torch.__version__,
                transformers=transformers.__version__,
                token_dtype="bfloat16",
                token_width=qwen_width,
                horizons=summary,
            ),
            indent=2,
        )
        + "\n"
    )
    if (OUT / "latency.json").is_file():
        plot_latency(json.loads((OUT / "latency.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-token-only", action="store_true")
    if not parser.parse_args().final_token_only:
        main()
    benchmark_final_token()
