"""Check the episode anchor and handedness of the four-way BabyAI heading probe."""
from scripts.run_babyai_probes import history_for_frame, target_matrix


def test_relative_heading_wraps_and_resets_per_episode():
    episodes = {
        "a": {"steps": [{"facing": d} for d in [3, 0, 1, 2]]},
        "b": {"steps": [{"facing": d} for d in [0, 3]]},
    }
    # Frame order can differ from episode order in an exported probe dataset.
    frames = [{"trajectory_id": tid, "timestep": t} for tid, t in
              [("b", 1), ("a", 1), ("a", 2), ("b", 0), ("a", 3), ("a", 0)]]
    labels, names = target_matrix(frames, "relative_heading", episodes)
    assert [names[i] for i in labels.argmax(axis=1)] == [
        "left", "right", "opposite", "same", "left", "same"
    ]


def test_heading_label_is_absent_from_encoder_history():
    episode = {"task_desc": "go to the blue key", "steps": [
        {"facing": 3, "facing_name": "up", "obs": "a wall", "action": "turn right"},
        {"facing": 0, "facing_name": "right", "obs": "a blue key", "action": "pick up"},
    ]}
    assert history_for_frame(episode, 1, None, 510) == (
        "Goal: go to the blue key\nObservation: a wall\nAction: turn right\nObservation: a blue key"
    )
