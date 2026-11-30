"""Feature schema shared by V5 training and Studio inference."""

from __future__ import annotations

import numpy as np

from pingpong_highlight.pipeline import scene_audio as audio
from pingpong_highlight.pipeline import scene_vision as vision

VERSION = "tt-scene-v5-projective-snr-2"
FEATURES = (
    "peak_density",
    "peak_density_surrounding",
    "peak_density_excess",
    "local_variance",
    "relative_variance",
    "surrounding_variance",
    "interval_coverage",
    "tempo_local",
    "tempo_shift",
    "pause_before_first_impact",
    "peak_snr_low",
    "peak_snr_median",
    "peak_snr_high",
    "regional_energy_10",
    "regional_energy_50",
    "regional_energy_90",
    "regional_energy_98",
    "relative_energy_90",
    "long_gap_fraction",
    "near_motion",
    "far_motion",
    "court_motion",
    "global_motion",
    "pan",
    "bilateral_activity",
    "balance",
    "alternation",
    "impact_alignment",
    "court_contrast",
    "alternating_bursts",
    "player_travel_mean",
    "player_travel_max",
    "player_width_range",
    "player_visibility",
    "burst_length",
    "context_repeat_share",
    "lateral_coverage_relative_to_local_context",
    "depth_coverage_relative_to_local_context",
    "lateral_coverage_relative_to_recording",
    "depth_coverage_relative_to_recording",
    "local_motion_autocorrelation",
    "context_motion_autocorrelation",
    "context_motion_pause_share",
    "local_impact_periodicity",
    "context_impact_periodicity",
)


def motion_scale(flow: np.ndarray) -> np.ndarray:
    energy = np.maximum(np.quantile(flow[:, :5], 0.90, axis=0), [0.001, 0.001, 0.001, 0.04, 0.08])
    return np.r_[energy, np.maximum(_coverage(flow), 0.06)]


def _coverage(windows: np.ndarray) -> np.ndarray:
    ranges = np.full(4, np.nan)
    for i, column in enumerate(range(9, 13)):
        track = windows[:, column]
        track = track[np.isfinite(track)]
        if len(track) >= 6:
            ranges[i] = np.ptp(np.quantile(track, [0.12, 0.88]))
    result = []
    for band in (ranges[::2], ranges[1::2]):
        valid = band[np.isfinite(band)]
        result.append(float(valid.mean()) if len(valid) else 0.0)
    return np.array(result)


def _motion_repetition(series: np.ndarray) -> float:
    center = np.minimum(series, 5) - np.minimum(series, 5).mean()
    power = float(np.dot(center, center))
    if power <= 1e-5:
        return 0.0
    return float(
        max(
            (
                np.dot(center[lag:], center[:-lag]) / power
                for lag in range(2, min(10, len(center) // 3))
            ),
            default=0.0,
        )
    )


def _acoustic_repetition(peaks: np.ndarray) -> float:
    if len(peaks) < 5:
        return 0.0
    periods = np.arange(0.37, 1.41, 0.02)
    phase = (peaks - peaks[0])[:, None] / periods[None, :]
    return float(np.max(np.abs(np.mean(np.exp(2j * np.pi * phase), axis=0))))


def context_patterns(track, flow, block, normals, scale, left, right):
    start, end = max(0, round((left - 36) * vision.FPS)), round((right + 36) * vision.FPS)
    surround = flow[start:end]
    span = _coverage(block)
    context = _coverage(surround)
    motion = np.max(surround[:, :2] / scale[:2], axis=1)
    peak_start, peak_end = np.searchsorted(track.peaks, [left - 36, right + 36])
    near, far = np.searchsorted(track.peaks, [left, right])
    short, long = track.peaks[near:far], track.peaks[peak_start:peak_end]
    return [
        *np.clip(span / np.maximum(context, 0.08), 0, 2.0),
        *np.clip(context / scale[5:7], 0, 2.0),
        _motion_repetition(np.max(normals[:, :2], axis=1)),
        _motion_repetition(motion),
        float(np.mean(motion < 0.29)),
        _acoustic_repetition(short),
        _acoustic_repetition(long),
    ]


def _displacement(block: np.ndarray) -> tuple[float, float, float, float]:
    steps, spread, support = [], [], []
    for start in (9, 11):
        points = block[:, start : start + 2]
        valid = np.isfinite(points).all(axis=1)
        support.append(float(valid.mean()))
        differ = np.diff(points, axis=0)[valid[1:] & valid[:-1]]
        dist = np.linalg.norm(differ * [1.525, 2.74], axis=1)
        plausible = dist[dist <= 0.9]
        steps.append(float(np.mean(plausible)) if len(plausible) else 0.0)
        if valid.sum() >= 3:
            lo, hi = np.quantile(points[valid, 0], [0.10, 0.90])
            spread.append(float((hi - lo) * 1.525))
    return (
        float(np.mean(steps)),
        max(steps),
        float(np.mean(spread)) if spread else 0.0,
        float(np.mean(support)),
    )


def _sequential_alternation(values: np.ndarray) -> tuple[float, float]:
    peaks = np.flatnonzero(np.max(values, axis=1) >= 0.65)
    active = np.argmax(values[peaks], axis=1)
    valid = (np.diff(peaks) >= 1) & (np.diff(peaks) <= 4)
    changed = np.diff(active) != 0
    return float(np.mean(changed[valid])) if valid.any() else 0.0, float((changed & valid).sum())


def _longest_burst(hits: np.ndarray) -> int:
    if not len(hits):
        return 0
    breaks = np.r_[0, np.flatnonzero(np.diff(hits) > 1.12) + 1, len(hits)]
    return int(np.max(np.diff(breaks)))


def extract(
    track: audio.AcousticTrack,
    flow: np.ndarray,
    scale: np.ndarray,
    left: float,
    right: float,
    duration: float,
) -> tuple[np.ndarray, dict]:
    if not 0 <= left < right <= duration + 0.04:
        raise ValueError("V5 feature window lies outside the original recording")
    right = min(right, duration)
    sonic = audio.section(track, left, right, duration)
    i, j = (int(np.ceil(t * vision.FPS)) for t in (left, right))
    block = flow[i:j]
    if not len(block):
        raise ValueError("V5 feature window has no sampled video frames")
    energy = block[:, :5] / scale[:5]
    norms = np.minimum(energy, 8.0)
    floor_left, floor_right = max(0, i - 30 * vision.FPS), min(len(flow), j + 30 * vision.FPS)
    context = np.r_[flow[floor_left:i, 2], flow[j:floor_right, 2]] / scale[2]
    contrast = float(np.mean(norms[:, 2]) - np.mean(context)) if len(context) else 0.0
    activity = float(np.mean(np.minimum(norms[:, 0], norms[:, 1]) >= 0.22))
    balance = float(
        np.mean(
            np.minimum(norms[:, 0], norms[:, 1]) / np.maximum(np.max(norms[:, :2], axis=1), 0.05)
        )
    )
    alternation, slices = _sequential_alternation(norms[:, :2])
    hits = sonic["hits"]
    indices = np.clip(np.rint(hits * vision.FPS).astype(int), 0, len(flow) - 1)
    # Nearby views can move independently. Confirmation is measured only in
    # the perspective-corrected table's playing ends at a local acoustic hit.
    sync = []
    for idx in indices:
        nearest = flow[max(0, idx - 1) : idx + 2, :2] / scale[:2]
        sync.append(np.max(nearest))
    alignment = float(np.mean(np.asarray(sync) >= 0.45)) if sync else 0.0
    gap_break = float(np.mean(np.diff(hits) >= 1.28)) if len(hits) > 1 else 0.0
    density = sonic["density"]
    outer = sonic["context_density"]
    local_var = sonic["rhythm_variance"]
    long_var = sonic["context_rhythm_variance"]
    burst = _longest_burst(hits)
    vector = np.array(
        [
            density,
            outer,
            density - outer,
            float(np.log1p(25 * local_var)) if local_var is not None else -0.5,
            sonic["relative_variance"],
            float(np.log1p(25 * long_var)) if long_var is not None else -0.5,
            min(1.0, sonic["valid_intervals"] / 8),
            sonic["gap_median"],
            sonic["gap_median"] - sonic["gap_context_median"],
            sonic["pause"],
            *sonic["peak_snr_quantiles"],
            *sonic["energy_quantiles"],
            sonic["snr_p90"],
            gap_break,
            *np.quantile(norms, 0.80, axis=0),
            activity,
            balance,
            alternation,
            alignment,
            contrast,
            slices / max(right - left, 0.25),
            *_displacement(block),
            burst / max(right - left, 0.25),
            min(density, outer) / max(density, outer, 0.10),
            *context_patterns(track, flow, block, norms, scale, left, right),
        ],
        dtype=np.float32,
    )
    if vector.shape != (len(FEATURES),) or not np.isfinite(vector).all():
        raise ValueError("V5 features differ from the portable schema")
    return vector, {
        "impact_count": len(hits),
        "peak_density": density,
        "context_density": outer,
        "first_impact_sec": float(hits[0]) if len(hits) else None,
        "rhythm_variance": local_var,
        "context_rhythm_variance": long_var,
        "relative_variance": sonic["relative_variance"],
        "burst": burst,
        "pause": sonic["pause"],
        "bilateral_activity": activity,
        "motion_contrast": contrast,
        "impact_alignment": alignment,
        "opposition": (activity + balance + alignment) / 3,
    }
