from collections import Counter


def classify_diagnostic(per_frame: list[dict], production_votes: list[tuple[str, float]], minimum_target_frames: int, dominant_share: float) -> str:
    detections = [item for frame in per_frame for item in frame["detections"]]
    if not detections:
        return "NO_BOXES"
    target_detections = [item for item in detections if item["target"]]
    if not target_detections:
        return "NON_TARGET_DOMINATES"
    production_targets = [item for item in target_detections if item["above_production_threshold"]]
    if not production_targets:
        return "TARGET_BELOW_THRESHOLD"
    labels = {item["label"] for item in production_targets}
    if len(labels) > 1:
        return "TARGET_CONFLICT"
    if len(production_votes) < minimum_target_frames:
        return "TEMPORAL_CONSENSUS_FAIL"
    counts = Counter(label for label, _ in production_votes)
    if counts.most_common(1)[0][1] / len(production_votes) < dominant_share:
        return "TEMPORAL_CONSENSUS_FAIL"
    return "OTHER"
