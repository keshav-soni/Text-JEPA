"""Training-split admission, distinct-trajectory handling, and replay integrity."""

import json
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def api():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/import_agentg2.py"))


def entry(game_id):
    return {"game_id": game_id, "game_file": f"json_2.1.1/train/{game_id}/game.tw-pddl", "task_type": "pick_and_place_simple"}


@pytest.fixture
def manifests():
    return {
        "train": {"task/trial_T1": entry("task/trial_T1")},
        "valid_seen": {"task/trial_T2": entry("task/trial_T2")},
        "valid_unseen": {"task/trial_T3": entry("task/trial_T3")},
    }


def row(source_id="task_trial_T1", actions=None):
    return {"id": source_id, "task_type": "pick_and_place_simple", "actions": ["look"] if actions is None else actions, "think": ["never copy reasoning into training"]}


@pytest.mark.parametrize("source_id, reason", [
    ("task_trial_T2", "heldout_valid_seen"),
    ("task_trial_T3", "heldout_valid_unseen"),
    ("task_trial_T4", "unknown_game_id"),
    ("task", "malformed_id"),
    ("task/../../trial_T1", "malformed_id"),
])
def test_rejects_untrusted_ids(api, manifests, source_id, reason):
    admitted, report = api["audit_rows"]([row(source_id)], manifests)
    assert admitted == []
    assert report["rejection_reasons"] == {reason: 1}


def test_keeps_distinct_traces_for_same_episode(api, manifests):
    records = [row(actions=["look"]), row(actions=["look", "inventory"]), row(actions=[" look "])]
    traces, report = api["audit_rows"](records, manifests)
    assert len(traces) == 2
    assert report["exact_duplicate_rows_removed"] == 1
    assert report["games_with_multiple_distinct_trajectories"] == 1
    assert traces[0]["source_rows"] == [0, 2]
    assert all("think" not in trace for trace in traces)


@pytest.mark.parametrize("change, reason", [({"actions": []}, "invalid_actions"), ({"actions": [""]}, "invalid_actions"), ({"task_type": "different"}, "task_type_mismatch")])
def test_rejects_bad_records(api, manifests, change, reason):
    record = {**row(), **change}
    _, report = api["audit_rows"]([record], manifests)
    assert report["rejection_reasons"] == {reason: 1}


class State(dict):
    def __init__(self, feedback, **fields):
        super().__init__(fields)
        self.feedback = feedback


class Environment:
    def __init__(self, path, outcomes, wrong_path=False):
        self.path, self.outcomes, self.wrong_path = path, outcomes, wrong_path
        self.executed = []
        self.closed = False

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        return State("Room observation.\nYour task is to: put an object on a table.", **{
            "extra.gamefile": str(self.path) + (".wrong" if self.wrong_path else ""),
            "admissible_commands": ["look", "inventory"], "won": False,
        })

    def step(self, action):
        self.executed.append(action)
        observation, won, done = self.outcomes[len(self.executed) - 1]
        return State(observation, won=won, admissible_commands=["look", "inventory"]), float(won), done

    def close(self):
        self.closed = True


def replay(api, manifests, tmp_path, actions, outcomes, wrong_path=False):
    traces, _ = api["audit_rows"]([row(actions=actions)], manifests)
    trace = traces[0]
    path = tmp_path / trace["game_file"]
    path.parent.mkdir(parents=True)
    path.write_text("game content for protocol test")
    environment = Environment(path, outcomes, wrong_path)
    episode = api["replay_trace"](trace, tmp_path, {"seed": 42}, factory=lambda _: environment)
    assert environment.closed
    return episode, environment


def test_records_real_feedback_and_stops_at_terminal(api, manifests, tmp_path):
    episode, env = replay(api, manifests, tmp_path, ["look", "inventory"], [("Exact terminal feedback.", True, True)])
    assert episode["success"]
    assert env.executed == ["look"]
    assert episode["steps"][-1] == {"obs": "Exact terminal feedback.", "action": None}
    assert episode["unused_source_actions"] == 1
    assert "think" not in json.dumps(episode)


def test_done_without_won_is_not_success(api, manifests, tmp_path):
    episode, _ = replay(api, manifests, tmp_path, ["look"], [("Stopped without success.", False, True)])
    assert not episode["success"]
    assert episode["termination"] == "environment_terminated"


def test_exhausting_actions_is_not_success(api, manifests, tmp_path):
    episode, _ = replay(api, manifests, tmp_path, ["look"], [("Still in room.", False, False)])
    assert not episode["success"]
    assert episode["termination"] == "actions_exhausted"


def test_invalid_action_is_retained_without_repair(api, manifests, tmp_path):
    episode, env = replay(api, manifests, tmp_path, ["made up command", "look"], [
        ("Nothing happens.", False, False), ("Real terminal feedback.", True, True),
    ])
    assert episode["success"]
    assert episode["termination"] == "success"
    assert env.executed == ["made up command", "look"]
    assert episode["steps"][0]["no_op"] is True
    assert episode["steps"][1]["obs"] == "Nothing happens."
    assert episode["steps"][1]["no_op"] is False
    assert episode["no_op_transitions"] == 1
    report = api["replay_report"]([episode])
    assert report["successful_no_op_transitions"] == 1
    assert report["successful_trajectories_with_no_ops"] == 1


def test_no_ops_do_not_turn_incomplete_trace_into_success(api, manifests, tmp_path):
    episode, env = replay(api, manifests, tmp_path, ["invalid", "look"], [
        ("Nothing happens.", False, False), ("Still in the room.", False, False),
    ])
    assert not episode["success"]
    assert episode["termination"] == "actions_exhausted"
    assert episode["no_op_transitions"] == 1
    assert env.executed == ["invalid", "look"]


def test_wrong_reset_game_cannot_be_exported(api, manifests, tmp_path):
    episode, env = replay(api, manifests, tmp_path, ["look"], [], wrong_path=True)
    assert not episode["success"]
    assert env.executed == []
    assert "different game file" in episode["error"]


def test_journal_recovers_only_complete_records(api, tmp_path):
    path = tmp_path / "replay.jsonl"
    record = {"trajectory_id": "trace", "source": {"run_fingerprint": "run"}}
    complete = json.dumps(record).encode() + b"\n"
    path.write_bytes(complete + b'{"incomplete":')
    assert api["load_journal"](path, "run") == {"trace": record}
    assert path.read_bytes() == complete
    with pytest.raises(ValueError, match="provenance changed"):
        api["load_journal"](path, "different")
