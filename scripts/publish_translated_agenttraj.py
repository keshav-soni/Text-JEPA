"""Publish a separate corpus with the user-authorized placement translation."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path


import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import shutil

from import_agentg2 import load_manifests, sha256, write_json
from import_agenttraj_l import read_jsonl, sequence_key
from publish_agenttraj_expansion import actions, atomic_link, counts, merge, PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    lock = (run_dir / ".publication.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    run = json.loads((run_dir / "run.json").read_text())
    assert run["action_translation"] == "put_in_on_to_move_to_v1"
    parent = Path(run["parent_run"])
    parent_verification = json.loads((parent / "publication_verified.json").read_text())
    assert parent_verification["verified"]
    reused_bytes = (parent / "added_agenttraj_l.jsonl").read_bytes()
    assert sha256(reused_bytes) == run["reused_added_sha256"] == parent_verification["added_sha256"]
    reused = [json.loads(line) for line in reused_bytes.splitlines()]
    verified = json.loads((run_dir / "replay_verification.json").read_text())
    assert verified["verified"] and verified["observation_spot_checks"]["matched"]
    assert sha256((run_dir / "successful_replays.jsonl").read_bytes()) == verified["successful_export_sha256"]
    assert sha256((run_dir / "replay.jsonl").read_bytes()) == verified["journal_sha256"]
    baseline_bytes = Path(run["baseline_path"]).read_bytes()
    assert sha256(baseline_bytes) == run["baseline_sha256"]
    baseline = [json.loads(line) for line in baseline_bytes.splitlines()]
    successful = read_jsonl(run_dir / "successful_replays.jsonl")
    failures = read_jsonl(run_dir / "failed_replays.jsonl")
    assert len(successful)+len(failures) == run["expected_candidates"]
    translated_added, duplicates = merge(baseline+reused, successful)
    added = reused+translated_added
    combined = baseline+added
    manifests, hashes = load_manifests(Path(run["data_root"]))
    assert hashes == run["manifest_sha256"]
    assert len({sequence_key(e["task_id"], actions(e)) for e in combined}) == len(combined)
    assert len({e["trajectory_id"] for e in combined}) == len(combined)
    for episode in combined:
        assert episode["task_id"] in manifests["train"]
        assert episode["task_id"] not in manifests["valid_seen"] and episode["task_id"] not in manifests["valid_unseen"]
        assert episode["success"] and episode["steps"][-1]["action"] is None and len(actions(episode)) >= 3
    rows = [dict(source="agentg2", scope="original_training", **counts(baseline)),
            dict(source="agenttraj_l", scope="reused_unchanged_training", **counts(reused)),
            dict(source="agenttraj_l_translated", scope="candidate_replays", **counts(successful+failures)),
            dict(source="agenttraj_l_translated", scope="successful_replays_before_dedup", **counts(successful)),
            dict(source="agenttraj_l_translated", scope="failed_replays_excluded", **counts(failures)),
            dict(source="agenttraj_l_translated", scope="added_training_after_dedup", **counts(translated_added)),
            dict(source="agenttraj_l_all", scope="all_added_training", **counts(added)),
            dict(source="agentg2+agenttraj_l", scope="combined_training", **counts(combined))]
    translated_bytes = b"".join((json.dumps(e)+"\n").encode() for e in translated_added)
    added_bytes = reused_bytes+translated_bytes
    combined_bytes = baseline_bytes+added_bytes
    assert baseline_bytes.endswith(b"\n") and reused_bytes.endswith(b"\n")
    for name, payload in [("added_translated_agenttraj_l.jsonl", translated_bytes),
                          ("added_agenttraj_l.jsonl", added_bytes), ("alfworld_train.jsonl", combined_bytes)]:
        target = run_dir / name
        if target.exists():
            assert target.read_bytes() == payload, "Do not replace another dataset identity"
        else:
            temporary = target.with_suffix(".jsonl.tmp")
            temporary.write_bytes(payload)
            temporary.replace(target)
    assert counts(read_jsonl(run_dir / "alfworld_train.jsonl")) == counts(combined)
    assert (run_dir / "alfworld_train.jsonl").read_bytes().startswith((parent / "alfworld_train.jsonl").read_bytes())
    results = result_path(PROJECT / 'results', run["experiment"])
    archive = PROJECT / "results/archive/alfworld/text-jepa" / run["experiment"]
    results.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    identity = archive / "dataset_identity.json"
    if identity.exists():
        assert json.loads(identity.read_text())["run_directory"] == str(run_dir)
    write_json(identity, dict(run_directory=str(run_dir), experiment=run["experiment"]))
    merge_report = dict(rows=rows, duplicate_executed_trajectory_ids=duplicates,
        duplicate_successful_replays_removed=len(duplicates), added_task_types=dict(Counter(e["task_type"] for e in added)),
        failed_terminations=dict(Counter(e["termination"] for e in failures)),
        executed_translated_commands=sum(s.get("action_translated", False) for e in translated_added for s in e["steps"]))
    write_json(run_dir / "merge_report.json", merge_report)
    with (results / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, title in zip(axes, ["trajectories", "transitions", "three_step_windows"],
                              ["Successful trajectories", "Environment transitions", "K=3 training windows"]):
        base, unchanged, translated = rows[0][key], rows[1][key], rows[5][key]
        ax.bar(["Original", "Expanded"], [base, base], color="#4777af", label="Agent-G2")
        ax.bar(["Original", "Expanded"], [0, unchanged], bottom=[base, base], color="#56a58b", label="AgentTraj-L unchanged")
        ax.bar(["Original", "Expanded"], [0, translated], bottom=[base, base+unchanged], color="#da963e", label="AgentTraj-L translated")
        for index, number in enumerate([base, base+unchanged+translated]):
            ax.text(index, number, f"{number:,}", ha="center", va="bottom")
        ax.set_ylim(0, (base+unchanged+translated)*1.15)
        ax.set_title(title)
        ax.set_ylabel("Count")
    axes[0].legend(fontsize=7)
    fig.suptitle("Verified corpus expansion with explicit placement-command translation")
    fig.tight_layout()
    figure = results / "dataset_comparison.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    total, original, new = counts(combined), counts(baseline), counts(added)
    description = f"""# Agent-G2 + AgentTraj-L corpus with translated placement commands

Completed dataset expansion: **{new['trajectories']:,} new AgentTraj-L trajectories**, comprising **{len(reused):,} unchanged-command trajectories reused from the first replay** and **{len(translated_added):,} translated-command trajectories**. The active combined corpus has **{total['trajectories']:,} successful trajectories**, **{total['transitions']:,} real environment transitions**, and **{total['three_step_windows']:,} K=3 training windows**, across the same **3,553 official training games**. This is data preparation, not model training or held-out evaluation. No training losses or convergence curve apply.

![Verified dataset counts](dataset_comparison.png)

[Recorded corpus metrics](metrics.csv). The final K=3 window count is **{total['three_step_windows']/original['three_step_windows']:.3f}×** the original 18,042. Windows overlap and are not guaranteed unique model inputs or physical transitions.

## Source, translation and admission

Use the [pinned source audit]({PROJECT}/results/alfworld/text-jepa/dataset_preparation/source_audit/README.md) and preserve the [separate unchanged-command experiment]({PROJECT}/results/alfworld/text-jepa/dataset_preparation/unchanged_commands/README.md). AgentTraj-L revision `cb518f5359f0b635a6b8c0c5cbf0469939a927c7`, `alfworld_train.json`, SHA-256 `423a6316906b56359d350cded873bf55b7642881056f830beb4b649e4243e52f`. Original Agent-G2 bytes and source provenance remain preserved.

The user explicitly authorized a separately versioned translation after the first replay exposed the dialect mismatch. Apply exactly one rule, **`put OBJECT in/on RECEPTACLE` → `move OBJECT to RECEPTACLE`**, named `put_in_on_to_move_to_v1`. The pinned games' compiled grammar and successful Agent-G2 traces use the latter form. Preserve original commands in `source_action`, executed commands in `action`, and per-step `action_translated` / `translation_rule` fields, plus episode-level translation provenance. All other commands remain unchanged. This is translated training data, never mislabeled as an unchanged-source replay.

Only previously unsuccessful, audited training-ID candidates with at least one applicable translation are considered. [Translation audit]({archive}/translation_audit.json): {run['expected_candidates']:,} distinct candidates remain after exact full-sequence baseline/reused-data deduplication. Replay in real ALFWorld 0.4.2 / TextWorld 1.7.0, seed 42, maximum 200 steps, no expert wrapper. Stop at actual environment termination and keep genuine invalid-action no-ops. Source reasoning and source observations are excluded from exported training states.

Translated replay produced **{len(successful):,} successes** and **{len(failures):,} unsuccessful episodes**, all of which are preserved. Final executed-sequence deduplication removed **{len(duplicates):,}** successful replays; **{len(translated_added):,}** were added to the already-verified unchanged-command corpus. No action repairs beyond the declared rule. AgentInstruct, the 239 unknown AgentTraj-L IDs, two malformed source rows and official validation games remain excluded. No new held-out split or model training.

## Verification, limitations and artifacts

All replay records are checked against source commands using an independent line-based parser, then the declared translation is independently reapplied. Verify all manifest memberships, source/game/journal hashes, command provenance, termination alignment, actual success, no-op signals and report counts. Upstream Gym spot checks match **{verified['observation_spot_checks']['trajectories']} trajectories / {verified['observation_spot_checks']['transitions']} transitions**, covering **{verified['observation_spot_checks']['task_types']} task types** and available failure/no-op examples. Combined exports are independently recounted and contain unique executed `(game ID, action sequence)` pairs. The file starts with the exact original Agent-G2 bytes and the unchanged-command corpus bytes in their original order. Counts retain real no-ops: {total['no_op_transitions']:,} in the combined corpus.

This adds paths through existing games rather than new games or scenes. Longer histories may be truncated more often under the unchanged 510-token history budget. Translation is narrowly scoped; remaining failures may contain other invalid actions, incomplete plans or incompatible source behavior. More trajectories alone do not establish a generalization improvement.

- [Active combined corpus]({run_dir}/alfworld_train.jsonl), [all added AgentTraj-L episodes]({run_dir}/added_agenttraj_l.jsonl), [new translated episodes only]({run_dir}/added_translated_agenttraj_l.jsonl).
- [Original Agent-G2 corpus]({run['baseline_path']}), [reused unchanged-command episodes]({parent}/added_agenttraj_l.jsonl), [excluded translated failures]({run_dir}/failed_replays.jsonl).
- [Frozen source, replay journal, commands, logs and persistent monitor]({run_dir}). [Source/translation provenance]({archive}/provenance.json), [replay report]({archive}/replay_report.json), [independent replay verification]({archive}/replay_verification.json), [merge report]({archive}/merge_report.json), [publication verification]({archive}/publication_verified.json).

The active project `data/trajectories/alfworld_train.jsonl` now points to this corpus. Dedicated original/unchanged/translated data links remain available. Existing checkpoints and historical training results retain their original dataset identities. No commits or pushes.
"""
    (results / "README.md").write_text(description)
    for name in ["translation_audit.json", "provenance.json", "replay_report.json", "replay_verification.json", "merge_report.json", "pilot_report.json"]:
        shutil.copyfile(run_dir / name, archive / name)
    entry = f"- [ALFWorld / Text-JEPA: AgentTraj-L corpus with explicit placement translation](alfworld/text-jepa/{result_relative_path(run['experiment'])}/README.md) — {len(added):,} total new trajectories; {total['three_step_windows']:,} K=3 windows.\n"
    index = PROJECT / "results/README.md"
    if f"(alfworld/text-jepa/{result_relative_path(run['experiment'])}/README.md)" not in index.read_text():
        with index.open("a") as stream:
            stream.write(entry)
    readme = PROJECT / "README.md"
    marker = "## AgentTraj-L placement-translation expansion"
    if marker not in readme.read_text():
        with readme.open("a") as stream:
            stream.write(f"\n{marker}\n\nThe active dataset is now **{total['trajectories']:,} trajectories, {total['transitions']:,} transitions and {total['three_step_windows']:,} K=3 windows**. It reuses verified unchanged AgentTraj-L trajectories and adds separately labeled placement-command translations. Original corpora, checkpoints and historical reports are preserved. [Recipe, measured counts and verification](results/alfworld/text-jepa/{result_relative_path(run['experiment'])}/README.md).\n")
    links = PROJECT / "data/trajectories"
    active = links / "alfworld_train.jsonl"
    target = run_dir / "alfworld_train.jsonl"
    assert active.is_symlink() and active.resolve() in [(parent / "alfworld_train.jsonl").resolve(), target.resolve()]
    for name, path in [("alfworld_agenttraj_l_unchanged_train.jsonl", parent / "added_agenttraj_l.jsonl"),
                       ("alfworld_agenttraj_l_translated_train.jsonl", run_dir / "added_translated_agenttraj_l.jsonl")]:
        link = links / name
        if link.exists() or link.is_symlink():
            assert link.is_symlink() and link.resolve() == path.resolve()
        else:
            link.symlink_to(path)
    # The generic AgentTraj-L link follows the current complete AgentTraj-L addition.
    atomic_link(links / "alfworld_agenttraj_l_train.jsonl", run_dir / "added_agenttraj_l.jsonl")
    atomic_link(active, target)
    assert sha256(active.read_bytes()) == sha256(combined_bytes)
    with (results / "metrics.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == len(rows) and all(all(s[k] == str(v) for k, v in r.items()) for s, r in zip(saved, rows))
    publication = dict(verified=True, dataset_path=str(target), dataset_sha256=sha256(combined_bytes),
        baseline_sha256=run["baseline_sha256"], baseline_preserved=True, reused_unchanged_sha256=sha256(reused_bytes),
        added_sha256=sha256(added_bytes), translated_added_sha256=sha256(translated_bytes),
        active_training_link=str(active), results_directory=str(results), counts=total, added_counts=new,
        translated_added_counts=counts(translated_added), reused_unchanged_counts=counts(reused),
        figure_sha256=sha256(figure.read_bytes()), metrics_sha256=sha256((results / "metrics.csv").read_bytes()),
        unique_executed_game_action_sequences=len(combined), training_only=True,
        action_translation=run["action_translation"])
    write_json(run_dir / "publication_verified.json", publication)
    shutil.copyfile(run_dir / "publication_verified.json", archive / "publication_verified.json")
    shutil.copyfile(run_dir / "run.json", archive / "run.json")
    print(json.dumps(publication, indent=2), flush=True)


if __name__ == "__main__":
    main()
