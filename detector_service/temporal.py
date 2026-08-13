from __future__ import annotations

from collections import Counter


def aggregate_temporal(
    frame_votes: list[tuple[str, float] | None],
    *,
    minimum_support: int = 6,
    minimum_consecutive: int = 3,
    minimum_window_share: float = 0.20,
    minimum_class_purity: float = 0.70,
) -> tuple[str | None, float, dict]:
    """Aggregate target evidence against the complete temporal window.

    Empty/non-target frames remain in the denominator. This prevents a few
    scattered target boxes from becoming a semantic answer.
    """
    votes = [vote for vote in frame_votes if vote is not None]
    counts = Counter(label for label, _ in votes)
    if not counts:
        return None, 0.0, {"support": 0, "consecutive": 0, "window_share": 0.0, "purity": 0.0}
    label, support = counts.most_common(1)[0]
    consecutive = best = 0
    for vote in frame_votes:
        if vote is not None and vote[0] == label:
            consecutive += 1
            best = max(best, consecutive)
        else:
            consecutive = 0
    window_share = support / len(frame_votes) if frame_votes else 0.0
    purity = support / len(votes)
    detail = {
        "support": support,
        "consecutive": best,
        "window_share": round(window_share, 4),
        "purity": round(purity, 4),
    }
    if (
        support < minimum_support
        or best < minimum_consecutive
        or window_share < minimum_window_share
        or purity < minimum_class_purity
    ):
        return None, 0.0, detail
    confidence = sum(value for name, value in votes if name == label) / support
    return label, confidence, detail
