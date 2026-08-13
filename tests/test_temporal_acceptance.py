from detector_service.temporal import aggregate_temporal


def test_three_scattered_targets_do_not_match():
    frames = [None] * 30
    frames[2] = ("tolong", 0.8)
    frames[14] = ("tolong", 0.9)
    frames[27] = ("tolong", 0.85)
    label, _, detail = aggregate_temporal(frames)
    assert label is None
    assert detail["support"] == 3
    assert detail["consecutive"] == 1


def test_sustained_target_matches_full_window_rule():
    frames = [None] * 12 + [("iya", 0.9)] * 8 + [None] * 10
    label, confidence, detail = aggregate_temporal(frames)
    assert label == "iya"
    assert confidence == 0.9
    assert detail["window_share"] >= 0.20


def test_conflicting_target_votes_fail_purity():
    frames = [("iya", 0.9)] * 6 + [("tolong", 0.9)] * 5 + [None] * 19
    label, _, detail = aggregate_temporal(frames)
    assert label is None
    assert detail["purity"] < 0.70
