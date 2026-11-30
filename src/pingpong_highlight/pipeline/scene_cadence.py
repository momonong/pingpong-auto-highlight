"""Spectral-flux cadence cues for excluding sustained table-tennis drills."""

from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline.audio import analyze_audio
from pingpong_highlight.pipeline.models import MediaInfo

VERSION = "table-tennis-cadence-1"
DIMENSION = 10
_BAND_FILTER = (
    "aresample=16000:async=1:first_pts=0,highpass=f=2000,lowpass=f=4000,aformat=sample_fmts=s16"
)


def impact_peaks(source: Path, media: MediaInfo) -> np.ndarray:
    band = analyze_audio(source, media, sample_rate=16000, audio_filter=_BAND_FILTER)
    return np.fromiter((event.time for event in band.events), dtype=np.float64)


def _describe(times: np.ndarray, duration: float) -> tuple[list[float], int]:
    gaps = np.diff(times)
    valid = (gaps >= 0.16) & (gaps <= 1.25)
    rhythm = gaps[valid]
    count = len(rhythm)
    ends = np.r_[0, np.flatnonzero(~valid) + 1, len(times)]
    return [
        len(times) / duration,
        float(rhythm.mean()) if count else -1.0,
        float(rhythm.var()) if count >= 2 else -1.0,
        float(np.max(np.diff(ends))),
        float((gaps >= 1.25).sum()),
    ], count


def window(
    peaks: np.ndarray, start: float, end: float, duration: float
) -> tuple[np.ndarray, float]:
    end = min(end, duration)
    if not 0 <= start < end:
        raise ValueError("Cadence window is outside the original")
    left, right = max(0.0, start - 10), min(duration, end + 10)
    a, b, c, d = np.searchsorted(peaks, (left, start, end, right))
    nearby, outer_support = _describe(peaks[a:d], right - left)
    inner, inner_support = _describe(peaks[b:c], end - start)
    regularity = max(inner[2], nearby[2]) if inner_support >= 5 and outer_support >= 8 else np.inf
    return np.asarray(inner + nearby, dtype=np.float32), regularity
