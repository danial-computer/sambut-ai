from detector_service.diagnostics import classify_diagnostic


def frame(*detections):
    return {"detections": list(detections)}


def detection(label, confidence, target):
    return {
        "label": label,
        "confidence": confidence,
        "target": target,
        "above_production_threshold": confidence >= 0.5,
    }


def test_diagnostic_failure_categories():
    assert classify_diagnostic([frame()], [], 3, 0.7) == "NO_BOXES"
    assert classify_diagnostic([frame(detection("Ambil", 0.8, False))], [], 3, 0.7) == "NON_TARGET_DOMINATES"
    assert classify_diagnostic([frame(detection("Iya", 0.2, True))], [], 3, 0.7) == "TARGET_BELOW_THRESHOLD"
    mixed = [frame(detection("Iya", 0.8, True), detection("Tidak", 0.7, True))]
    assert classify_diagnostic(mixed, [("iya", 0.8)], 3, 0.7) == "TARGET_CONFLICT"
    assert classify_diagnostic([frame(detection("Iya", 0.8, True))], [("iya", 0.8)], 3, 0.7) == "TEMPORAL_CONSENSUS_FAIL"


def test_diagnostic_success_is_other():
    frames = [frame(detection("Iya", 0.8, True)) for _ in range(3)]
    assert classify_diagnostic(frames, [("iya", 0.8)] * 3, 3, 0.7) == "OTHER"
