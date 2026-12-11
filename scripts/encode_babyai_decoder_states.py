"""Encode BabyAI decoder frames with the frozen Text-JEPA observation encoder.

Uses the frozen 768-dimensional ModernBERT token mean, matching
probe / predictor space so current and predicted states share one decoder.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data.tokenizer_utils import build_history_string
from models.text_jepa import TextJEPA
from prepare_portable_training_babyai import frozen_backbone
from state_probe_common import digest, save


def history_for_frame(episode: dict, timestep: int, tokenizer, max_tokens: int) -> str:
    steps = episode["steps"][:timestep]
    current = {"obs": episode["steps"][timestep]["obs"], "action": None}
    return build_history_string(
        task_desc=episode.get("task_desc", ""),
        history_steps=steps + [current],
        max_tokens=max_tokens,
        tokenizer=tokenizer,
    )


def load_episodes(*paths: Path) -> dict[str, dict]:
    by_id = {}
    for path in paths:
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                ep = json.loads(line)
                by_id[ep["trajectory_id"]] = ep
    return by_id


@torch.inference_mode()
def encode(args) -> None:
    manifest = json.loads((args.data / "manifest.json").read_text())
    run_meta = json.loads((args.world_model / "run.json").read_text())
    config = json.loads((args.world_model / "config.yaml").read_text()) if (
        args.world_model / "config.yaml"
    ).exists() else {}
    # config.yaml may be JSON (as written by prepare_portable_training_babyai)
    if isinstance(config, str):
        config = json.loads(config)
    max_tokens = int(config.get("max_history_tokens", 510))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    backbone = frozen_backbone(run_meta)
    model = TextJEPA(model_name=backbone, **run_meta["model"]).cuda().eval()
    model.encoders.obs_head.load_state_dict(checkpoint["modules"]["observation"])
    # action/predictor unused for current-state encoding
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)

    episodes = load_episodes(args.train, args.val, args.test)
    frames = []
    with gzip.open(args.data / "frames.jsonl.gz", "rt") as stream:
        for line in stream:
            frames.append(json.loads(line))
    assert len(frames) == manifest["views"]["current"]

    texts = []
    meta_states = []
    for frame in frames:
        ep = episodes[frame["trajectory_id"]]
        assert ep["steps"][frame["timestep"]]["obs"] == frame["obs"]
        texts.append(history_for_frame(ep, frame["timestep"], tokenizer, max_tokens))
        meta_states.append(
            {
                "trajectory_id": frame["trajectory_id"],
                "task_id": frame["game"],
                "timestep": frame["timestep"],
                "obs": frame["obs"],
                "split": frame["split"],
                "current": frame["current"],
            }
        )

    latent_dim = int(run_meta["model"]["latent_dim"])
    if args.views.exists():
        raise FileExistsError(args.views)
    if args.baseline.exists():
        raise FileExistsError(args.baseline)
    args.views.parent.mkdir(parents=True, exist_ok=True)
    args.baseline.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=args.views.parent) as tmp:
        dest = Path(tmp) / "views"
        dest.mkdir()
        table = np.lib.format.open_memmap(
            dest / "current.npy",
            mode="w+",
            dtype="float32",
            shape=(len(frames), latent_dim),
        )
        zs = []
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            tokens = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to("cuda")
            z = model.encoders.encode_observation(
                tokens.input_ids, tokens.attention_mask
            ).float().cpu().numpy()
            table[start : start + len(batch)] = z
            zs.append(torch.from_numpy(z))
            if start % 2048 == 0:
                print(f"Encoded {start + len(batch)}/{len(texts)}", flush=True)
        table.flush()
        assert np.isfinite(table).all()
        z_all = torch.cat(zs, dim=0)
        train_idx = [i for i, s in enumerate(meta_states) if s["split"] == "train"]
        dev_idx = [i for i, s in enumerate(meta_states) if s["split"] == "dev"]
        mean = z_all[train_idx].mean(0)
        std = z_all[train_idx].std(0, unbiased=False)
        features = {
            "z": z_all,
            "states": meta_states,
            "mean": mean,
            "std": std,
            "train_indices": train_idx,
            "eval_indices": dev_idx,
            "representation": "text_jepa_obs_latent",
            "latent_dim": latent_dim,
            "world_model": str(args.world_model),
            "checkpoint": str(args.checkpoint),
        }
        torch.save(features, args.baseline / "features.pt")

        backbone_path = Path(backbone)
        encoder_weights = digest(backbone_path / "model.safetensors")
        tokenizer_sha = digest(backbone_path / "tokenizer.json")
        features_sha = digest(args.baseline / "features.pt")
        save(
            dest / "manifest.json",
            {
                "dataset_manifest_sha256": digest(args.data / "manifest.json"),
                "backbone": backbone,
                "encoder_weights_sha256": encoder_weights,
                "tokenizer_sha256": tokenizer_sha,
                "world_model_run": str(args.world_model),
                "checkpoint": str(args.checkpoint),
                "representation": "text_jepa_obs_latent",
                "latent_dim": latent_dim,
                "views": {"current": len(frames)},
                "sha256": {"current.npy": digest(dest / "current.npy")},
            },
        )
        save(
            args.baseline / "run.json",
            {
                "environment": "babyai",
                "qwen_path": args.qwen,
                "backbone": backbone,
                "encoder_weights_sha256": encoder_weights,
                "tokenizer_sha256": tokenizer_sha,
                "dataset_sha256": manifest["train_sha256"],
                "split_sha256": manifest["split_sha256"],
                "features_sha256": features_sha,
                "representation": "text_jepa_obs_latent",
                "latent_dim": latent_dim,
                "world_model": str(args.world_model),
                "checkpoint": str(args.checkpoint),
                "max_history_tokens": max_tokens,
            },
        )
        dest.rename(args.views)
    print(
        json.dumps(
            {
                "views": str(args.views),
                "baseline": str(args.baseline),
                "frames": len(frames),
                "latent_dim": latent_dim,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/decoder_tasks/babyai",
    )
    p.add_argument(
        "--world-model",
        type=Path,
        default=ROOT / "runs/babyai_fixed_mean",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs/babyai_fixed_mean/checkpoints/step_006000.pt",
    )
    p.add_argument(
        "--train",
        type=Path,
        default=ROOT / "data/trajectories/babyai_train.jsonl",
    )
    p.add_argument(
        "--val",
        type=Path,
        default=ROOT / "data/trajectories/babyai_val.jsonl",
    )
    p.add_argument(
        "--test",
        type=Path,
        default=ROOT / "data/trajectories/babyai_test.jsonl",
    )
    p.add_argument("--qwen", type=str, default=None)
    p.add_argument(
        "--views",
        type=Path,
        default=ROOT / "runs/babyai_decoder_views",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "runs/babyai_decoder_baseline",
    )
    args = p.parse_args()
    if not args.qwen:
        # Prefer Qwen3-4B snapshot if present under the local Hugging Face cache.
        hub = Path.home() / ".cache" / "huggingface" / "hub"
        snaps = sorted((hub / "models--Qwen--Qwen3-4B" / "snapshots").glob("*"))
        if not snaps:
            raise SystemExit("Pass --qwen or download Qwen/Qwen3-4B first.")
        args.qwen = str(snaps[-1])
    encode(args)
