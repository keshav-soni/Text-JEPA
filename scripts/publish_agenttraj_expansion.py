"""Verify, publish and activate the combined Agent-G2 / AgentTraj-L corpus."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path


import argparse
from collections import Counter
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil

from import_agentg2 import load_manifests, sha256, write_json
from import_agenttraj_l import read_jsonl, sequence_key

PROJECT = Path("/projects/bgzj/Text-JEPA")
EXPERIMENT = "agentg2_agenttraj_l_training_expansion"


def actions(episode):
    return [s["action"] for s in episode["steps"] if s.get("action") is not None]


def merge(baseline, successful):
    keys = {sequence_key(e["task_id"], actions(e)) for e in baseline}
    assert len(keys) == len(baseline)
    added, duplicates = [], []
    for episode in successful:
        assert episode["success"] and episode["steps"][-1]["action"] is None
        key = sequence_key(episode["task_id"], actions(episode))
        if key in keys:
            duplicates.append(episode["trajectory_id"])
        else:
            keys.add(key)
            added.append(episode)
    return added, duplicates


def counts(episodes):
    lengths = [len(actions(e)) for e in episodes]
    return dict(trajectories=len(episodes), unique_games=len({e["task_id"] for e in episodes}),
        transitions=sum(lengths), three_step_windows=sum(max(0, n-2) for n in lengths),
        no_op_transitions=sum(sum(s.get("no_op", False) for s in e["steps"]) for e in episodes))


def atomic_link(path, target):
    temporary = path.with_name(path.name + ".agenttraj-expansion.tmp")
    if temporary.is_symlink():
        temporary.unlink()
    assert not temporary.exists()
    temporary.symlink_to(target)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    lock = (run_dir / ".publication.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    run = json.loads((run_dir / "run.json").read_text())
    manifests, hashes = load_manifests(Path(run["data_root"]))
    assert hashes == run["manifest_sha256"]
    verified = json.loads((run_dir / "replay_verification.json").read_text())
    assert verified["verified"] and verified["observation_spot_checks"]["matched"]
    assert sha256((run_dir / "successful_replays.jsonl").read_bytes()) == verified["successful_export_sha256"]
    assert sha256((run_dir / "replay.jsonl").read_bytes()) == verified["journal_sha256"]
    baseline_bytes = Path(run["baseline_path"]).read_bytes()
    assert sha256(baseline_bytes) == run["baseline_sha256"]
    baseline = [json.loads(line) for line in baseline_bytes.splitlines()]
    successful = read_jsonl(run_dir / "successful_replays.jsonl")
    failures = read_jsonl(run_dir / "failed_replays.jsonl")
    assert len(successful)+len(failures) == 2156
    assert not any(e["success"] for e in failures)
    added, duplicate_ids = merge(baseline, successful)
    assert added, "No successful new trajectories; do not replace active corpus"
    combined = baseline + added
    for episode in combined:
        assert episode["task_id"] in manifests["train"]
        assert episode["task_id"] not in manifests["valid_seen"] and episode["task_id"] not in manifests["valid_unseen"]
        assert episode["success"] and len(actions(episode)) >= 3
    assert len({e["trajectory_id"] for e in combined}) == len(combined)
    rows = [dict(source="agentg2", scope="original_training", **counts(baseline)),
            dict(source="agenttraj_l", scope="all_candidate_replays", **counts(successful+failures)),
            dict(source="agenttraj_l", scope="successful_replays_before_dedup", **counts(successful)),
            dict(source="agenttraj_l", scope="failed_replays_excluded", **counts(failures)),
            dict(source="agenttraj_l", scope="added_training_after_dedup", **counts(added)),
            dict(source="agentg2+agenttraj_l", scope="combined_training", **counts(combined))]
    write_json(run_dir / "merge_report.json", dict(rows=rows,
        duplicate_executed_trajectory_ids=duplicate_ids,
        duplicate_successful_replays_removed=len(duplicate_ids),
        added_task_types=dict(Counter(e["task_type"] for e in added)),
        failed_terminations=dict(Counter(e["termination"] for e in failures))))
    extra_bytes = b"".join((json.dumps(e)+"\n").encode() for e in added)
    assert baseline_bytes.endswith(b"\n")
    combined_bytes = baseline_bytes+extra_bytes
    for name, payload in [("added_agenttraj_l.jsonl", extra_bytes), ("alfworld_train.jsonl", combined_bytes)]:
        target = run_dir / name
        if target.exists():
            assert target.read_bytes() == payload, "Never overwrite a different corpus identity"
        else:
            temp = target.with_suffix(".jsonl.tmp")
            temp.write_bytes(payload)
            temp.replace(target)
    # Verify the actual saved corpus, including exact preservation of base records.
    assert (run_dir / "alfworld_train.jsonl").read_bytes().startswith(baseline_bytes)
    assert counts(read_jsonl(run_dir / "alfworld_train.jsonl")) == counts(combined)
    results = result_path(PROJECT / 'results', EXPERIMENT)
    archive = PROJECT / "results/archive/alfworld/text-jepa" / EXPERIMENT
    results.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    identity = archive / "dataset_identity.json"
    if identity.exists():
        assert json.loads(identity.read_text())["run_directory"] == str(run_dir)
    write_json(identity, dict(run_directory=str(run_dir), experiment=EXPERIMENT,
                             baseline_sha256=run["baseline_sha256"]))
    with (results / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, title in zip(axes, ["trajectories", "transitions", "three_step_windows"],
                                 ["Successful trajectories", "Environment transitions", "K=3 training windows"]):
        values = [rows[0][metric], rows[4][metric]]
        ax.bar(["Original", "Expanded"], [values[0], values[0]], label="Agent-G2", color="#4777af")
        ax.bar(["Original", "Expanded"], [0, values[1]], bottom=[values[0], values[0]],
               label="New AgentTraj-L", color="#da963e")
        ax.set_title(title)
        ax.set_ylabel("Count")
        for index, value in enumerate([values[0], sum(values)]):
            ax.text(index, value, f"{value:,}", ha="center", va="bottom")
        ax.set_ylim(0, sum(values)*1.15)
    axes[0].legend(fontsize=8)
    fig.suptitle("Verified training corpus expansion; official training games only")
    fig.tight_layout()
    figure = results / "dataset_comparison.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    before, after = counts(baseline), counts(combined)
    new = counts(added)
    description = f"""# Agent-G2 + AgentTraj-L training corpus expansion

Completed replay, independent verification and corpus export. **Added {new['trajectories']:,} successful, distinct AgentTraj-L trajectories**, yielding **{after['trajectories']:,} trajectories**, **{after['transitions']:,} environment transitions** and **{after['three_step_windows']:,} K=3 windows** across the same **{after['unique_games']:,} official training games**. This is data preparation, with no model training or held-out evaluation scores. Seed 42, ALFWorld 0.4.2 / TextWorld 1.7.0; full training-episode isolation, no held-out split.

![Verified corpus counts](dataset_comparison.png)

[Recorded corpus metrics](metrics.csv). Counts include real environment no-ops. Window counts are overlapping trajectory windows, not distinct physical transitions or guaranteed unique tokenized model inputs. No loss/convergence curve applies to this dataset collection.

## Recipe and exclusions

Replay the 2,156 explicit training-ID candidates from the [completed source audit]({PROJECT}/results/alfworld/text-jepa/dataset_preparation/source_audit/README.md). Pinned AgentTraj-L revision `cb518f5359f0b635a6b8c0c5cbf0469939a927c7`, file `alfworld_train.json`, SHA-256 `423a6316906b56359d350cded873bf55b7642881056f830beb4b649e4243e52f`. Remove the explicit action envelope and surrounding command whitespace only; no aliases, repairs or expert policy. Reset and step the real environment, seed 42; stop at actual termination. Preserve genuine invalid-action no-ops and final observations. Source reasoning and source-supplied observations do not enter training records. A five-per-task-type pilot precedes full replay; journal records support resumption.

The source audit already excluded 239 unknown game IDs, two malformed action sequences and 23 exact Agent-G2 matches. Of the 2,156 replay candidates, **{len(successful):,} won** and **{len(failures):,} failed to win**; failed episodes are preserved separately and excluded. Deduplication after terminal trimming removed **{len(duplicate_ids):,} successful replays** whose executed game/action sequences were already present. Only the remaining **{len(added):,}** were added. AgentInstruct remains excluded pending full game/trial identification. Both official validation manifests remain excluded.

The original Agent-G2 file and all its records remain byte-for-byte unchanged. The combined file begins with those exact bytes, followed by the new records. The active project training link now uses this combined corpus. Existing checkpoints, historical results and scripts pinned to the original work corpus retain their original dataset identity; no training was launched. Original windows: {before['three_step_windows']:,}; combined windows: {after['three_step_windows']:,}, a {after['three_step_windows']/before['three_step_windows']:.3f}× increase. Longer action histories may truncate more often under the unchanged 510-token history budget; this collection does not establish a generalization benefit.

## Verification and provenance

All 2,156 journal/export records are checked for source commands, provenance, training membership, game hashes, exact terminal alignment, validity/no-op signals and report counts. Independent source command extraction uses a separate line-based parser. Upstream Gym observation/action/reward/done/success spot checks cover {verified['observation_spot_checks']['trajectories']} trajectories and {verified['observation_spot_checks']['transitions']} transitions, covering {verified['observation_spot_checks']['task_types']} successful task types and available failure/no-op examples. The merged corpus is independently recounted, every executed game/action sequence is unique, and baseline bytes/hashes are preserved.

- [Combined training corpus]({run_dir}/alfworld_train.jsonl), [added AgentTraj-L episodes]({run_dir}/added_agenttraj_l.jsonl), [all successful replays]({run_dir}/successful_replays.jsonl), [excluded failures]({run_dir}/failed_replays.jsonl).
- [Original Agent-G2 corpus]({run['baseline_path']}); [frozen source, logs, replay journal and launch/monitor records]({run_dir}).
- [Replay verification]({archive}/replay_verification.json), [replay report]({archive}/replay_report.json), [merge report]({archive}/merge_report.json), [provenance]({archive}/provenance.json), [publication verification]({archive}/publication_verified.json).

Reproduce using the frozen commands in [run.json]({run_dir}/run.json); do not overwrite this dataset identity with another source collection. No commits or pushes were made.
"""
    (results / "README.md").write_text(description)
    for name in ["provenance.json", "replay_report.json", "replay_verification.json", "merge_report.json", "pilot_report.json"]:
        shutil.copyfile(run_dir / name, archive / name)
    index = PROJECT / "results/README.md"
    entry = f"- [ALFWorld / Text-JEPA: expanded Agent-G2 + AgentTraj-L corpus](alfworld/text-jepa/{result_relative_path(EXPERIMENT)}/README.md) — {len(added):,} new verified trajectories; {after['three_step_windows']:,} total K=3 windows.\n"
    text = index.read_text()
    if f"({('alfworld/text-jepa/'+result_relative_path(EXPERIMENT)+'/README.md')})" not in text:
        index.write_text(text.rstrip()+"\n"+entry)
    readme = PROJECT / "README.md"
    marker = "## Expanded Agent-G2 + AgentTraj-L training corpus"
    if marker not in readme.read_text():
        with readme.open("a") as stream:
            stream.write(f"\n{marker}\n\nThe active training path now uses the independently verified combined corpus: **{after['trajectories']:,} trajectories, {after['transitions']:,} transitions and {after['three_step_windows']:,} K=3 windows**, adding {len(added):,} AgentTraj-L trajectories to the preserved Agent-G2 corpus. All episodes are from the original 3,553 training games. No model training was launched. [Dataset recipe, exclusions and verification](results/alfworld/text-jepa/{result_relative_path(EXPERIMENT)}/README.md). Earlier Agent-G2 sections describe the preserved original corpus.\n")
    links = PROJECT / "data/trajectories"
    active = links / "alfworld_train.jsonl"
    expected_old = Path(run["baseline_path"]).resolve()
    expected_new = (run_dir / "alfworld_train.jsonl").resolve()
    assert active.is_symlink() and active.resolve() in [expected_old, expected_new]
    for name, target in [("alfworld_agentg2_train.jsonl", expected_old),
                         ("alfworld_agenttraj_l_train.jsonl", run_dir / "added_agenttraj_l.jsonl")]:
        path = links / name
        if path.exists() or path.is_symlink():
            assert path.is_symlink() and path.resolve() == target.resolve()
        else:
            path.symlink_to(target)
    # Activation happens only after verified exports and human-facing artifacts exist.
    atomic_link(active, expected_new)
    assert active.resolve() == expected_new and sha256(active.read_bytes()) == sha256(combined_bytes)
    with (results / "metrics.csv").open() as stream:
        saved_rows = list(csv.DictReader(stream))
    assert len(saved_rows) == len(rows)
    for saved, row in zip(saved_rows, rows):
        assert all(saved[k] == str(v) for k, v in row.items())
    publication = dict(verified=True, dataset_path=str(expected_new), dataset_sha256=sha256(combined_bytes),
        baseline_sha256=run["baseline_sha256"], added_sha256=sha256(extra_bytes),
        baseline_preserved=True, active_training_link=str(active), results_directory=str(results),
        counts=after, added_counts=new, figure_sha256=sha256(figure.read_bytes()),
        metrics_sha256=sha256((results / "metrics.csv").read_bytes()),
        unique_executed_game_action_sequences=len(combined), training_only=True)
    write_json(run_dir / "publication_verified.json", publication)
    shutil.copyfile(run_dir / "publication_verified.json", archive / "publication_verified.json")
    shutil.copyfile(run_dir / "run.json", archive / "run.json")
    print(json.dumps(publication, indent=2), flush=True)


if __name__ == "__main__":
    main()
