from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generative_alfworld import BASE, Chat, Episode
from read_generative_alfworld import native_prompt, transcript

EP = Episode(
    "id-secret",
    "game-secret",
    "type-secret",
    "goal",
    ("O0", "FIRST feedback", "FINAL feedback"),
    ("A0", "A1-secret"),
)


def test_qwen_multiturn_loss_and_causal_prefix():
    from transformers import AutoTokenizer

    if not BASE.is_dir():
        pytest.skip("pinned Qwen tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    chat = Chat(tok)
    ids, labels = chat.training(EP)
    for t in (0, 1):
        prompt = chat.prefix(EP, t)
        assert ids[: len(prompt)] == prompt
        target = chat.answer(EP.observations[t + 1])
        assert labels[len(prompt) : len(prompt) + len(target)] == target
        modified = replace(
            EP,
            observations=EP.observations[: t + 1] + ("OTHER",) * (len(EP.actions) - t),
        )
        assert chat.prefix(modified, t) == prompt
    assert [v for v in labels if v != -100] == chat.answer(
        EP.observations[1]
    ) + chat.answer(EP.observations[2])
    assert "secret" not in tok.decode(chat.prefix(EP, 0))
    assert "A1-secret" in tok.decode(chat.prefix(EP, 1))


def test_rollout_and_masked_inverse_hide_future_feedback_and_last_command():
    history = transcript(EP, 0, ["P1", "P2"])
    assert [s["obs"] for s in history] == ["O0", "P1", "P2"]
    prompt = native_prompt(EP, history, "inverse question", True)
    assert "A0" in prompt and "P1" in prompt and "P2" in prompt
    assert (
        "A1-secret" not in prompt
        and "FINAL feedback" not in prompt
        and "FIRST feedback" not in prompt
    )
    assert "A1-secret" in native_prompt(EP, history, "Where?", False)


def test_scores_join_native_control_at_endpoint(tmp_path, monkeypatch):
    import csv
    import gzip
    import json

    import score_generative_alfworld as scorer

    def json_file(p, value):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))

    def lines(p, values):
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt") as f:
            for row in values:
                f.write(json.dumps(row) + "\n")
        return scorer.digest(p)

    ep = replace(EP, observations=("start", "true"), actions=("go",))
    monkeypatch.setattr(scorer, "episodes", lambda: {"train": {}, "dev": {ep.tid: ep}})
    monkeypatch.setattr(scorer, "DATA", tmp_path)
    monkeypatch.setattr(scorer, "LATENT", tmp_path)
    run, control = tmp_path / "run", tmp_path / "control"
    cfg = dict(trajectory_ids=[ep.tid], horizon=1, split="dev", dataset="fixture")
    for d in (run, control):
        json_file(d / "config.json", cfg)
    window = dict(trajectory_id=ep.tid, start=0, end=1, horizon=1)
    native = dict(window, task="inverse", answers=["go"], prediction="wait")
    reference = tmp_path / "validation_rollouts"
    pred = dict(rollout={"text": "true", "terminated": True})
    labels = dict(
        trajectory_id=ep.tid, timestep=1, task="previous_valid", answers=["yes"]
    )
    lines(tmp_path / "state_dev.jsonl.gz", [labels])
    lines(
        tmp_path / "inverse_dev.jsonl.gz",
        [dict(labels, task="inverse", answers=["go"])],
    )
    valid = dict(window, task="previous_valid", answers=["yes"], prediction="yes")
    sha = lines(
        reference / "predictions.jsonl.gz",
        [
            dict(window, task="reconstruction", answers=["true"], predictions=pred),
            dict(native, predictions=pred),
            dict(valid, predictions=pred),
        ],
    )
    json_file(reference / "provenance.json", {"predictions_sha256": sha})
    name = "horizon_01.jsonl.gz"
    sha = lines(run / name, [dict(window, prediction="guess", terminated=True)])
    json_file(run / "complete.json", {"files": {name: sha}, "games": 1})
    reader = run / "reader_native"
    json_file(
        reader / "config.json", {"forecasts": scorer.digest(run / "complete.json")}
    )
    json_file(reader / "complete.json", {name: lines(reader / name, [native, valid])})
    gold = control / "reader_native_gold"
    gname = "horizon_00.jsonl.gz"
    sha = lines(
        gold / gname,
        [
            dict(native, start=1, horizon=0, prediction="go"),
            dict(valid, start=1, horizon=0),
        ],
    )
    json_file(gold / "complete.json", {gname: sha})

    for source, expected in [(None, ""), (control, "1.0")]:
        out = tmp_path / "results"
        scorer.summarize(run, out, source)
        with (out / "metrics.csv").open() as stream:
            row = next(
                r
                for r in csv.DictReader(stream)
                if r["series"] == "native"
                and r["task"] == "inverse"
                and r["subset"] == "all"
            )
        assert row["score"] == "0.0" and row["latent"] == ""
        assert row["native_real_history"] == expected


def test_sft_matches_shifted_assistant_only_cross_entropy():
    from types import SimpleNamespace
    import torch
    from torch.nn import functional as F
    from train_generative_alfworld import loss_sum

    embedding = torch.nn.Embedding(8, 4)
    head = torch.nn.Linear(4, 8)
    model = SimpleNamespace(
        model=lambda input_ids, **_: SimpleNamespace(
            last_hidden_state=embedding(input_ids)
        ),
        lm_head=head,
    )
    ids = torch.tensor([[1, 2, 3, 4, 5], [2, 1, 4, 0, 0]])
    labels = torch.tensor([[-100, -100, 3, 4, 5], [-100, -100, 4, -100, -100]])
    mask = ids != 0
    actual = loss_sum(model, ids, labels, mask)
    expected = F.cross_entropy(
        head(embedding(ids))[:, :-1].reshape(-1, 8),
        labels[:, 1:].flatten(),
        reduction="sum",
    )
    torch.testing.assert_close(actual, expected)
