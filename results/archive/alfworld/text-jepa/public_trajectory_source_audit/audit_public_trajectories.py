"""Static, training-isolated audit of pinned AgentTraj-L and AgentInstruct files.

Does not replay environments, collect data, or modify the production corpus.
Requires pyarrow==18.1.0 only for the pinned AgentInstruct parquet file.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import zipfile

from import_agentg2 import canonical_id, load_manifests

SOURCES = [
    dict(name="agenttraj_l", repository="AgentGym/AgentTraj-L",
         revision="cb518f5359f0b635a6b8c0c5cbf0469939a927c7",
         filename="alfworld_train.json",
         sha256="423a6316906b56359d350cded873bf55b7642881056f830beb4b649e4243e52f"),
    dict(name="agentinstruct", repository="zai-org/AgentInstruct",
         revision="e252cf78ced8a0ea5f62cfd591784cdbbddbac8a",
         filename="data/alfworld-00000-of-00001-302ad687bb3817a4.parquet",
         sha256="d272314940a75333b65885cb9f6e7427340f63ddb15adf2242b2f82bf32c1dd6"),
]


def digest(value):
    return hashlib.sha256(value).hexdigest()


def fingerprint(game, actions):
    return digest(json.dumps([game, actions], separators=(",", ":")).encode())


def observation(text, initial=False):
    """Remove presentation wrappers only; preserve words, punctuation, case."""
    text = text.split("AVAILABLE ACTIONS:")[0]
    if initial:
        marker = "You are in the middle of a room."
        if marker not in text:
            raise ValueError("missing_initial_room_marker")
        text = text[text.index(marker):]
    return " ".join(text.split())


def parse_record(row):
    conversations = row.get("conversations")
    if not isinstance(conversations, list) or len(conversations) < 4:
        raise ValueError("missing_conversation")
    if [c.get("from") for c in conversations[:3]] != ["human", "gpt", "human"]:
        raise ValueError("unexpected_preamble_roles")
    actions, observations = [], []
    for turn, message in enumerate(conversations[2:], 2):
        expected = "human" if turn % 2 == 0 else "gpt"
        if message.get("from") != expected:
            raise ValueError(f"unexpected_role_at_{turn}")
        text = message.get("value")
        if not isinstance(text, str):
            raise ValueError(f"nontext_message_at_{turn}")
        if expected == "human":
            observations.append(observation(text, initial=turn == 2))
        else:
            # Strip a single explicit action envelope, case-insensitively.
            # Never infer a command from reasoning or repair/alias a command.
            markers = list(re.finditer(r"(?:^|\n)[ \t]*ACTION[ \t]*:", text, re.I))
            if len(markers) != 1:
                raise ValueError(f"action_marker_count_{len(markers)}_at_{turn}")
            action = text[markers[0].end():].strip()
            if not action or "\n" in action:
                raise ValueError(f"empty_or_multiline_action_at_{turn}")
            actions.append(action)
    if not actions:
        raise ValueError("empty_action_sequence")
    return actions, observations, conversations[-1]["from"] == "human"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path,
                        default=Path("/work/hdd/bgzj/skumar4/text-jepa"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.runtime_root
    source_root = root / "datasets/public_trajectory_audit"
    manifests, manifest_hashes = load_manifests(root / "alfworld")
    baseline_path = root / "datasets/agentg2/b7df19d08971/alfworld_train.jsonl"
    baseline_bytes = baseline_path.read_bytes()
    baseline = [json.loads(line) for line in baseline_bytes.splitlines() if line]
    assert len(baseline) == len(manifests["train"]) == 3553
    baseline_executed, baseline_original = set(), set()
    baseline_initial_actions = set()
    initial_games = defaultdict(set)
    initial_by_game = {}
    for episode in baseline:
        game = episode["task_id"]
        assert game in manifests["train"] and episode["success"]
        initial = observation(episode["steps"][0]["obs"], initial=True)
        initial_games[initial].add(game)
        initial_by_game[game] = initial
        executed = [s["action"] for s in episode["steps"] if s.get("action") is not None]
        baseline_executed.add(fingerprint(game, executed))
        baseline_initial_actions.add(fingerprint(initial, executed))
    raw_baseline_path = root / "datasets/agentg2/b7df19d08971/raw/alfworld_sft_data.jsonl"
    if not raw_baseline_path.exists():
        # Locate the exact pinned raw source, never substitute another release.
        choices = list((root / "datasets/agentg2/b7df19d08971").glob("**/alfworld_sft_data.jsonl"))
        if len(choices) != 1:
            raise ValueError(f"Expected one pinned Agent-G2 source, got {choices}")
        raw_baseline_path = choices[0]
    baseline_source_bytes = raw_baseline_path.read_bytes()
    assert digest(baseline_source_bytes) == "d33448624ff58e4e6f4ee0d4c77a4372f619bec8c6beb4c5d24f1f1043f484b1"
    for row in map(json.loads, baseline_source_bytes.splitlines()):
        baseline_original.add(fingerprint(canonical_id(row["id"]), [a.strip() for a in row["actions"]]))
    archive = root / "alfworld/downloads/json_2.1.3_tw-pddl.zip"
    with zipfile.ZipFile(archive) as bundle:
        archive_files = set(bundle.namelist())
    all_rows, issues, summaries, candidates = [], [], [], []
    source_provenance = []
    explicit_transcripts = defaultdict(set)
    explicit_initial_actions = defaultdict(set)
    all_candidate_keys = set()
    for source in SOURCES:
        name = source["name"]
        path = source_root / name / source["revision"][:12] / "raw" / source["filename"]
        payload = path.read_bytes()
        assert digest(payload) == source["sha256"]
        source_provenance.append(dict(source, path=str(path), bytes=len(payload),
                                      url=f"https://huggingface.co/datasets/{source['repository']}/resolve/{source['revision']}/{source['filename']}"))
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            records = pq.read_table(path).to_pylist()
        else:
            records = json.loads(payload)
        seen_keys, rows, lengths = set(), [], []
        for index, record in enumerate(records):
            source_id = record.get("item_id", record.get("id"))
            out = dict(source=name, row_index=index, source_id=source_id,
                       game_id="", identity_status="", split="unknown", parse_status="ok",
                       action_count="", projected_three_step_windows="", has_terminal_observation=False,
                       duplicate_within_source=False, matches_agentg2_executed=False,
                       matches_agentg2_original=False, new_replay_candidate=False,
                       initial_observation_matches_id="", initial_training_game_candidates=0,
                       initial_only_training_game_hint="", exact_transcript_training_game_candidates=0,
                       exact_transcript_training_game_hint="", sequence_sha256="",
                       matches_agentg2_initial_and_actions=False,
                       matches_agenttraj_l_initial_and_actions=False)
            try:
                game = canonical_id(source_id)
                out.update(game_id=game, identity_status="explicit_game_id")
                out["split"] = next((s for s, games in manifests.items() if game in games), "unknown")
                if out["split"] == "unknown":
                    out["archive_membership"] = ",".join(s for s in manifests
                        if f"json_2.1.1/{s}/{game}/game.tw-pddl" in archive_files) or "absent"
            except ValueError:
                out["identity_status"] = "no_full_game_id"
            try:
                actions, obs, terminal = parse_record(record)
                lengths.append(len(actions))
                out.update(action_count=len(actions), projected_three_step_windows=max(0, len(actions)-2),
                           has_terminal_observation=terminal)
                possible = sorted(initial_games.get(obs[0], set()))
                out["initial_training_game_candidates"] = len(possible)
                if len(possible) == 1:
                    out["initial_only_training_game_hint"] = possible[0]
                transcript = digest(json.dumps([actions, obs], separators=(",", ":")).encode())
                initial_actions = fingerprint(obs[0], actions)
                out["matches_agentg2_initial_and_actions"] = initial_actions in baseline_initial_actions
                if out["split"] == "train":
                    game = out["game_id"]
                    out["initial_observation_matches_id"] = obs[0] == initial_by_game[game]
                    key = fingerprint(game, actions)
                    out.update(sequence_sha256=key, duplicate_within_source=key in seen_keys,
                               matches_agentg2_executed=key in baseline_executed,
                               matches_agentg2_original=key in baseline_original)
                    seen_keys.add(key)
                    explicit_transcripts[transcript].add(game)
                    explicit_initial_actions[initial_actions].add(game)
                    out["new_replay_candidate"] = not (out["duplicate_within_source"] or
                        out["matches_agentg2_executed"] or out["matches_agentg2_original"])
                    if out["new_replay_candidate"]:
                        all_candidate_keys.add(key)
                        candidates.append(dict(source=name, row_index=index, source_id=source_id,
                            game_id=game, trajectory_id=key, actions=actions, replay_verified=False,
                            initial_observation_matches_id=out["initial_observation_matches_id"]))
                elif out["identity_status"] == "no_full_game_id":
                    out["matches_agenttraj_l_initial_and_actions"] = bool(explicit_initial_actions.get(initial_actions))
                    possible_transcripts = sorted(explicit_transcripts.get(transcript, set()))
                    out["exact_transcript_training_game_candidates"] = len(possible_transcripts)
                    if len(possible_transcripts) == 1:
                        out["exact_transcript_training_game_hint"] = possible_transcripts[0]
            except (ValueError, KeyError, TypeError) as error:
                out["parse_status"] = str(error)
                issues.append(dict(source=name, row_index=index, source_id=source_id,
                                   error=str(error), record=record))
            rows.append(out)
        eligible = [r for r in rows if r["new_replay_candidate"]]
        summary = dict(source=name, records=len(rows),
            explicit_training_id_rows=sum(r["split"] == "train" for r in rows),
            explicit_valid_seen_rows=sum(r["split"] == "valid_seen" for r in rows),
            explicit_valid_unseen_rows=sum(r["split"] == "valid_unseen" for r in rows),
            explicit_unknown_id_rows=sum(r["identity_status"] == "explicit_game_id" and r["split"] == "unknown" for r in rows),
            missing_full_game_id_rows=sum(r["identity_status"] == "no_full_game_id" for r in rows),
            parseable_rows=sum(r["parse_status"] == "ok" for r in rows),
            parse_error_rows=sum(r["parse_status"] != "ok" for r in rows),
            duplicate_training_sequences=sum(r["duplicate_within_source"] for r in rows),
            matches_agentg2_executed=sum(r["matches_agentg2_executed"] for r in rows),
            matches_agentg2_original=sum(r["matches_agentg2_original"] for r in rows),
            missing_final_observation_rows=sum(not r["has_terminal_observation"] for r in rows),
            unique_new_replay_candidates=len(eligible),
            candidate_games=len({r["game_id"] for r in eligible}),
            candidate_actions=sum(r["action_count"] for r in eligible),
            projected_candidate_three_step_windows=sum(r["projected_three_step_windows"] for r in eligible),
            candidate_initial_observation_mismatches=sum(not r["initial_observation_matches_id"] for r in eligible),
            initial_only_unique_training_hints=sum(bool(r["initial_only_training_game_hint"]) for r in rows if r["identity_status"] == "no_full_game_id"),
            exact_transcript_unique_training_hints=sum(bool(r["exact_transcript_training_game_hint"]) for r in rows if r["identity_status"] == "no_full_game_id"),
            matches_agentg2_initial_and_actions=sum(r["matches_agentg2_initial_and_actions"] for r in rows),
            matches_agenttraj_l_initial_and_actions=sum(r["matches_agenttraj_l_initial_and_actions"] for r in rows),
            parsed_action_min=min(lengths), parsed_action_median=statistics.median(lengths),
            parsed_action_max=max(lengths), parsed_actions=sum(lengths),
            replay_verified_trajectories=0, added_to_training=0)
        assert summary["explicit_training_id_rows"] + summary["explicit_valid_seen_rows"] + summary["explicit_valid_unseen_rows"] + summary["explicit_unknown_id_rows"] + summary["missing_full_game_id_rows"] == len(rows)
        assert summary["parseable_rows"] + summary["parse_error_rows"] == len(rows)
        summaries.append(summary)
        all_rows.extend(rows)
    write_csv(args.output / "trajectories.csv", all_rows)
    write_csv(args.output / "metrics.csv", summaries)
    with (args.output / "replay_candidates.jsonl").open("w") as stream:
        for row in candidates:
            stream.write(json.dumps(row) + "\n")
    write_json(args.output / "parse_issues.json", issues)
    report = dict(audit_type="static_admission_and_overlap_not_environment_replay",
        created_utc=datetime.now(timezone.utc).isoformat(), sources=source_provenance,
        manifest_sha256=manifest_hashes, baseline_path=str(baseline_path),
        baseline_sha256=digest(baseline_bytes), baseline_raw_path=str(raw_baseline_path),
        baseline_raw_sha256=digest(baseline_source_bytes), summaries=summaries,
        combined_unique_new_replay_candidates=len(all_candidate_keys),
        sequence_normalization="Explicit case-insensitive ACTION envelope removed; surrounding whitespace stripped only. No action aliases or repairs.",
        identity_policy="Only explicit full IDs in verified train manifest admitted as replay candidates. Initial-observation and transcript hints do not establish provenance or split membership.",
        window_scope="Projected from full parsed action sequences; no replay success or actual terminal length established.",
        production_training_unchanged=baseline_path.read_bytes() == baseline_bytes)
    assert report["production_training_unchanged"]
    write_json(args.output / "audit.json", report)
    shutil.copyfile(__file__, args.output / Path(__file__).name)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
