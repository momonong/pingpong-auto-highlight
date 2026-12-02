"""Original-frame regional pixel motion used by the frozen V5.5 feature schema."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import scene_vision
from pingpong_highlight.pipeline.media import MediaError, SceneInputUnavailable
from pingpong_highlight.pipeline.models import MediaInfo

FPS, WIDTH, HEIGHT = 12, 240, 136
CHANNELS = ("near_upper", "far_upper", "near_lower", "far_lower", "background")
CONTEXT_SECONDS = 24


def regions(anchors):
    # Same 480 x 272 display coordinates as the calibrated hip and box anchors.
    y, x = np.mgrid[:HEIGHT, :WIDTH] * 2 + 1
    distances = []
    for upper in (True, False):
        for hip_x, hip_y, height, spread_x, _ in anchors:
            center_y = hip_y + (-0.23 if upper else 0.18) * height
            radius_y = (0.33 if upper else 0.24) * height
            radius_x = max(0.44 * height, spread_x * 0.88)
            distances.append(((x - hip_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2)
    nearest = np.argmin(distances, axis=0)
    owner = np.where(np.min(distances, axis=0) <= 1, nearest, 4)
    masks = [(owner == i).astype(np.uint8) for i in range(5)]
    if any(m.sum() < 25 for m in masks):
        raise ValueError("Calibrated region is too small")
    return masks


def longest(flags):
    changes = np.diff(np.r_[False, flags, False].astype(int))
    return max(np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1), default=0) / FPS


def correlation(a, b):
    if min(a.std(), b.std()) < 1e-4:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def activity_peaks(values):
    # At 12 Hz, suppress neighboring maxima within a quarter second.
    indices = (
        np.flatnonzero(
            (values[1:-1] >= 0.65) & (values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])
        )
        + 1
    )
    keep = []
    for i in sorted(indices, key=lambda j: -values[j]):
        lo = max(0, i - 4)
        shelf = max(values[lo:i].min(), values[i + 1 : i + 5].min())
        if values[i] - shelf >= 0.24 and all(abs(i - j) >= 3 for j in keep):
            keep.append(i)
    return sorted(keep)


def window_features(trace, start, end):
    left, right = np.ceil(np.array([start, end]) * FPS - 1e-8).astype(int)
    right = min(right, len(trace))
    local = trace[left:right]
    if len(local) < 5:
        raise SceneInputUnavailable("V5.5 has too few measured pixel motion samples in the window")
    recent = trace[max(0, left - 4 * FPS) : left]
    after = trace[right : right + 4 * FPS]
    feat = {
        f"{name}_{stat}": float(val)
        for name, values in zip(CHANNELS, local.T, strict=True)
        for stat, val in (("mean", values.mean()), ("p90", np.quantile(values, 0.90)))
    }
    near, far = local[:, 0], local[:, 1]
    paired = np.sqrt(near * far)
    half_second = np.ones(6) / 6
    peak = (
        np.convolve(paired, half_second, mode="valid").max() if len(paired) >= 6 else paired.max()
    )
    feat["bilateral_halfsecond_peak"] = peak
    feat["bilateral_burst_vs_median"] = peak / (0.20 + np.median(paired))
    feat["both_active_share"] = np.mean(np.minimum(near, far) > 0.65)
    feat["both_quiet_longest_sec"] = longest(np.maximum(near, far) < 0.50)
    feat["upper_lower_ratio"] = local[:, :2].mean() / (0.20 + local[:, 2:4].mean())
    feat["outside_vs_main"] = local[:, 4].mean() / (0.20 + paired.mean())
    feat["side_balance"] = min(near.mean(), far.mean()) / (0.20 + max(near.mean(), far.mean()))
    feat["response_vs_sync"] = (
        max(correlation(near[k:], far[:-k]) for k in (2, 3, 4, 5)) if len(near) > 7 else 0.0
    )
    if len(near) > 7:
        reverse = max(correlation(far[k:], near[:-k]) for k in (2, 3, 4, 5))
        feat["response_vs_sync"] = min(reverse, feat["response_vs_sync"]) - correlation(near, far)
    events = sorted((i, side) for side, m in enumerate((near, far)) for i in activity_peaks(m))
    exchanges = [
        events[i][0] - events[i - 1][0]
        for i in range(1, len(events))
        if events[i][1] != events[i - 1][1] and 1 <= events[i][0] - events[i - 1][0] <= 12
    ]
    feat["opposite_side_peak_rate"] = len(exchanges) * FPS / len(local)
    feat["opposite_peak_interval_cv"] = (
        np.std(exchanges) / np.mean(exchanges) if len(exchanges) >= 3 else 0.0
    )
    feat["interval_cv_support"] = float(len(exchanges) >= 3)
    for tag, adj in (("pre", recent), ("post", after)):
        feat[f"{tag}_context_fraction"] = len(adj) / (4 * FPS)
        feat[f"{tag}_both_quiet_sec"] = longest(adj[:, :2].max(axis=1) < 0.5) if len(adj) else 0.0
        feat[f"{tag}_motion_vs_center"] = (
            adj[:, :2].mean() / (0.20 + local[:, :2].mean()) if len(adj) else 0.0
        )
    return feat


def describe(block):
    arms = block[:, :2]
    both_quiet = np.max(arms, axis=1) < 0.55
    both_busy = np.min(arms, axis=1) > 0.65
    active = np.convolve((~both_quiet).astype(float), np.ones(9) / 9, mode="same")
    padded = np.r_[False, both_quiet, False].astype(int)
    starts, ends = np.where(np.diff(padded) == 1)[0], np.where(np.diff(padded) == -1)[0]
    pauses = [
        i for i, j in zip(starts, ends, strict=True) if (j - i) >= FPS and i > 0 and j < len(block)
    ]
    reg = []
    events = []
    for side, motion in enumerate(arms.T):
        pos = np.asarray(activity_peaks(motion), dtype=int)
        gaps = np.diff(pos) / FPS
        plausible = gaps[(gaps >= 0.25) & (gaps <= 2.0)]
        reg.append(1 / (1 + np.std(plausible) / np.mean(plausible)) if len(plausible) >= 4 else 0.0)
        events.extend((i, side) for i in pos)
    events.sort()
    opposite = sum(s != t and 2 <= j - i <= 12 for (i, s), (j, t) in pairwise(events))
    return {
        "joint_quiet_share": both_quiet.mean(),
        "joint_active_share": both_busy.mean(),
        "joint_longest_quiet_s": longest(both_quiet),
        "sustained_motion_s": longest(active > 0.70),
        "full_pause_rate_per_10s": 10 * FPS * len(pauses) / len(block),
        "fewer_sided_recurrence": min(reg),
        "two_side_alternation_per_s": FPS * opposite / len(block),
        "offtable_relative": block[:, 4].mean() / (0.2 + np.sqrt(arms[:, 0] * arms[:, 1]).mean()),
    }


def track(source: Path, info: MediaInfo, anchors: np.ndarray, *, use_cuda: bool):
    import cv2

    try:
        masks = regions(anchors)
    except ValueError as error:
        raise SceneInputUnavailable(
            f"V5.5 pixel motion has insufficient calibrated regions: {error}"
        ) from error
    response = np.clip(np.arange(256) - 3, 0, 60).astype(np.uint8)
    before, data = None, []
    for frame in scene_vision.view_frames(
        source, info.rotation, cuda=use_cuda, width=WIDTH, height=HEIGHT, fps=FPS
    ):
        if before is None:
            data.append([0.0] * len(masks))
        else:
            change = cv2.LUT(cv2.absdiff(frame, before), response)
            data.append([cv2.mean(change, mask=mask)[0] for mask in masks])
        before = frame
    raw = np.asarray(data, dtype=np.float32)
    if not len(raw) or abs(len(raw) / FPS - info.duration) > 0.75 or not np.isfinite(raw).all():
        raise MediaError("V5.5 regional pixel motion lacks a complete original-frame clock")
    scale = np.maximum(np.quantile(raw, 0.80, axis=0), 0.25)
    return np.clip(raw / scale, 0, 8), {
        "pixel_motion_fps": FPS,
        "pixel_motion_frames": len(raw),
        "pixel_region_support": [int(mask.sum()) for mask in masks],
        "pixel_motion_p80": scale.tolist(),
    }


def context_values(trace, start, end):
    radius = CONTEXT_SECONDS * FPS
    left, right = np.ceil(np.array([start, end]) * FPS - 1e-8).astype(int)
    shoulders = [trace[max(0, left - radius) : left], trace[right : right + radius]]
    supported = [part for part in shoulders if len(part) >= FPS]
    if not supported:
        raise SceneInputUnavailable("V5.5 needs at least one second of observed adjacent context")
    weights = [len(part) for part in supported]
    measures = [describe(part) for part in supported]
    values = {k: np.average([m[k] for m in measures], weights=weights) for k in measures[0]}
    values["context_support"] = sum(weights) / (2 * radius)
    return {"pixel_long_pixel24_" + k: float(v) for k, v in values.items()}
