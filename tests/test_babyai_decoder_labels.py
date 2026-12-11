from scripts import babyai_decoder_labels as labels


def test_hidden_landmark_after_turn_movement_and_expiry(monkeypatch):
    monkeypatch.setattr(labels, "LANDMARKS", ("red key", "blue ball"))
    seen = dict(obs="You see a red key 1 step forward", facing=0, agent_pos=[2, 2], holding=None)
    turned = dict(obs="You see a wall 2 steps forward", facing=1, agent_pos=[2, 2], holding=None)
    advanced = dict(turned, agent_pos=[2, 3])
    episode = dict(trajectory_id="test", task_desc="go to the blue ball",
                   steps=[seen, turned, *[advanced] * 15])
    questions = list(labels.episode_questions(episode))
    answers = lambda task: [q[task][0] for q in questions]
    assert answers("front_tile")[:2] == ["red key", "empty"]
    assert answers("relative_heading")[:2] == ["same", "right"]
    assert answers("last_sighting_recency") == ["now", *(["1-3"] * 3), *(["4-7"] * 4),
                                               *(["8-15"] * 8), "not seen"]
    assert answers("remembered_landmark_position")[:3] == ["0,1", "-1,0", "-1,-1"]
    assert answers("remembered_landmark_position")[-1] == "not seen"


def test_ambiguous_and_carried_landmarks_excluded(monkeypatch):
    monkeypatch.setattr(labels, "LANDMARKS", ("red key", "blue ball", "yellow box"))
    step = dict(obs="You see a red key 1 step left, You see a red key 1 step right, "
                    "You carry a blue ball, You see a wall 1 step forward",
                facing=1, agent_pos=[2, 2], holding="blue ball")
    (qa,) = labels.episode_questions(dict(trajectory_id="test", task_desc="", steps=[step]))
    assert qa["front_tile"][0] == "wall"
    assert qa["last_sighting_recency"][1]["landmark"] == "yellow box"
