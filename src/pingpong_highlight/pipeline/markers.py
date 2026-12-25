"""Associate manual lap UTC seconds with verified original Pixel recordings."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime

from pingpong_highlight.pipeline.models import MediaInfo, PointCandidate

MarkerLookup = Callable[[float, float], list[int]]
PIXEL_ORIGINAL = re.compile(r"PXL_([0-9]{8}_[0-9]{9})(?:\.MP)?\.mp4", re.I)


def recording_offsets(
    name: str, media: MediaInfo, lookup: MarkerLookup | None
) -> tuple[list[float], bool]:
    """Return offsets and a clock-conflict flag. No mtime or upload-time fallback."""
    match = PIXEL_ORIGINAL.fullmatch(name)
    if lookup is None or not match:
        return [], False
    try:
        start = datetime.strptime(match[1], "%Y%m%d_%H%M%S%f").replace(tzinfo=UTC).timestamp()
    except ValueError:
        return [], False
    marks = lookup(start, start + media.duration)
    if not marks:
        return [], False
    # Some Pixel files are stamped at finalization. Check *both* possible endpoints.
    try:
        created = datetime.fromisoformat(media.creation_time or "")
        if created.tzinfo is None:
            return [], True
        delta = created.timestamp() - start
    except (TypeError, ValueError, OverflowError):
        return [], True
    if min(abs(delta), abs(delta - media.duration)) > 3:
        return [], True
    return [round(t - start, 3) for t in marks], False


def match_laps(candidates: list[PointCandidate], offsets: list[float]) -> list[list[int]]:
    # One second for clock / FIT rounding, up to ten for the player to press LAP.
    # Match on unpadded cores. Adjacent clips can share the same context window.
    return [
        [i for i, candidate in enumerate(candidates) if -1 <= t - candidate.end <= 10]
        for t in offsets
    ]
