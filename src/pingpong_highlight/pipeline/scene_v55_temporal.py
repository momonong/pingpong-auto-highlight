"""V5.3 temporal measurements and V5.5 two-player activity summaries."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from pingpong_highlight.pipeline import scene_audio, scene_features, scene_global
from pingpong_highlight.pipeline.media import SceneInputUnavailable

RECTIFIED = "table-rectified"
GLOBAL = "global-unrectified"
CONTEXT_SECONDS = 4.0
SIDES = ("near", "far")


CORE = (
    "impact_rate",
    "gap_cv",
    "gap_support",
    "median_gap",
    "long_gap_share",
    "context_impact_rate",
    "context_regular_share",
    "context_reset_rate",
    "flow_mean",
    "flow_p90",
    "flow_cv",
    "flow_context_log2",
    "flow_periodicity",
    "pose_speed",
    "pose_speed_p90",
    "wrist_speed",
    "paired_pose_share",
    "pose_step_support",
    "pose_context_log2",
    "band_snr_p90",
)


EDGE = (
    "flow_head_mid",
    "flow_tail_mid",
    "hits_head_mid",
    "hits_tail_mid",
    "band_head_mid",
    "band_tail_mid",
)


NAMES = CORE + EDGE


def ratio(a, b, floor):
    return float(np.log2((a + floor) / (b + floor)))


def third_ratios(flow, hits, band):
    """Log2 head/middle and tail/middle for three equal-duration intervals."""
    return [
        ratio(flow[0], flow[1], 0.05),
        ratio(flow[2], flow[1], 0.05),
        ratio(hits[0], hits[1], 0.5),
        ratio(hits[2], hits[1], 0.5),
        ratio(band[0], band[1], 0.05),
        ratio(band[2], band[1], 0.05),
    ]


def pose_motion(raw, fps, route):
    if route == RECTIFIED:
        center, height, hands = raw[:, :, :2], raw[:, :, 9], raw[:, :, 4:8]
    else:
        center = raw[:, :, :2] * [scene_global.WIDTH / scene_global.HEIGHT, 1.0]
        height, hands = raw[:, :, 2], raw[:, :, 5:9]
    points = np.concatenate((center, height[:, :, None], hands), axis=2)
    previous, current = points[:-1], points[1:].copy()
    if route == GLOBAL:
        # Detection confidence can reverse the order of the two visible players.
        def cost(next_players):
            movement = np.linalg.norm(next_players[:, :, :2] - previous[:, :, :2], axis=2)
            size = np.maximum((next_players[:, :, 2] + previous[:, :, 2]) / 2, 0.04)
            return np.where(np.isfinite(movement), np.minimum(movement / size, 2), 3).sum(axis=1)

        swap = cost(current[:, ::-1]) < cost(current)
        current[swap] = current[swap, ::-1]
    height = np.maximum((previous[:, :, 2] + current[:, :, 2]) / 2, 0.04)
    delta = np.linalg.norm(current[:, :, :2] - previous[:, :, :2], axis=2) / height
    linked = np.isfinite(delta) & (delta < 0.95)
    body = np.where(linked, delta * fps, np.nan)
    diff = (current[:, :, 3:] - previous[:, :, 3:]).reshape(-1, 2, 2, 2)
    wrist = np.linalg.norm(diff, axis=-1) * fps
    wrist[~linked] = np.nan
    return (
        np.pad(body, ((1, 0), (0, 0)), constant_values=np.nan),
        np.pad(wrist, ((1, 0), (0, 0), (0, 0)), constant_values=np.nan),
        np.isfinite(center[:, :, 0]).all(axis=1),
    )


def span(data, fps, start, end):
    lo, hi = np.ceil(np.asarray([start, end]) * fps).astype(int)
    return data[max(lo, 0) : max(hi, 0)]


def finite_values(array):
    return array[np.isfinite(array)]


def around(data, fps, start, end, duration):
    return np.concatenate(
        (
            span(data, fps, max(0, start - 15), start),
            span(data, fps, end, min(duration, end + 15)),
        )
    )


def feature_vector(track, start, end):
    audio, flow, fps, body, wrist, paired, band_energy, duration = track
    if not 0 <= start < end <= duration + 0.001:
        raise ValueError(f"Original-time interval out of range: {start}, {end} / {duration}")
    end = min(end, duration)
    times = np.linspace(start, end, 4)
    cuts = np.searchsorted(audio.peaks, times)
    hits = audio.peaks[cuts[0] : cuts[-1]]
    gaps = np.diff(hits)
    rally_gaps = gaps[(gaps >= 0.16) & (gaps <= 1.25)]
    enough = len(rally_gaps) >= 3
    left, right = max(start - 15, 0), min(end + 15, duration)
    ctx = np.searchsorted(audio.peaks, [left, right])
    density = (ctx[1] - ctx[0] - len(hits)) / max(start - left + right - end, 0.1)
    cadence = scene_global.context_cadence(audio.peaks, start, end, duration)
    moving = span(flow, scene_global.FPS, start, end)
    outside = around(flow, scene_global.FPS, start, end, duration)
    speed = finite_values(span(body, fps, start, end))
    context_body = finite_values(around(body, fps, start, end, duration))
    hand = finite_values(span(wrist, fps, start, end))
    local_body = float(np.mean(speed)) if len(speed) else 0.0
    core = [
        len(hits) / (end - start),
        np.std(rally_gaps) / np.mean(rally_gaps) if enough else 0.0,
        min(len(rally_gaps) / 3, 1),
        np.median(rally_gaps) if len(rally_gaps) else 0.0,
        np.mean(gaps > 1.25) if len(gaps) else 0.0,
        density,
        cadence[1],
        cadence[2],
        moving.mean(),
        np.quantile(moving, 0.9),
        moving.std() / (moving.mean() + 0.05),
        ratio(moving.mean(), outside.mean() if len(outside) else moving.mean(), 0.05),
        scene_features._motion_repetition(moving),
        local_body,
        np.quantile(speed, 0.90) if len(speed) else 0.0,
        np.quantile(hand, 0.75) if len(hand) else 0.0,
        span(paired, fps, start, end).mean(),
        np.isfinite(span(body, fps, start, end)).mean(),
        ratio(local_body, context_body.mean() if len(context_body) else local_body, 0.04),
        np.quantile(span(audio.local_snr, 1 / scene_audio.STEP, start, end), 0.90),
    ]
    thirds_flow = [span(flow, scene_global.FPS, a, b).mean() for a, b in pairwise(times)]
    thirds_band = [span(band_energy, 1 / scene_audio.STEP, a, b).mean() for a, b in pairwise(times)]
    values = np.asarray(core + third_ratios(thirds_flow, np.diff(cuts), thirds_band), np.float32)
    if values.shape != (len(NAMES),) or not np.isfinite(values).all():
        raise ValueError("Incomplete temporal feature measurement")
    return values.tolist()


def exchange(times, a, b, hits, start, end):
    """Score a compact exchange and the surrounding evidence on a seconds grid."""
    if len(times) < 4:
        raise SceneInputUnavailable("V5.5 semantic context needs at least four source samples")
    hits = np.asarray(hits, dtype=float)
    step = float(np.median(np.diff(times)))
    in_window = (times >= start) & (times < end)
    if not in_window.any():
        raise SceneInputUnavailable("V5.5 semantic window has no sampled original time")
    left = times[in_window]
    observed = np.isfinite(a) & np.isfinite(b)
    a, b = np.nan_to_num(a), np.nan_to_num(b)

    # A half-second reaction after either side qualifies as bilateral. The
    # lower of the two physical intensities suppresses a single-player walk.
    def nearby_max(values):
        padded = np.pad(values, (1, 1), constant_values=0)
        return np.maximum.reduce([padded[: len(values)], values, padded[2:]])

    short = 1.5
    lead = np.searchsorted(hits, left)
    tails = np.searchsorted(hits, left + short)
    hit_rate = (tails - lead) / short
    bilateral = np.minimum(nearby_max(a), nearby_max(b))
    merged = 0.60 * np.clip(bilateral[in_window], 0, 3) + 0.40 * np.minimum(hit_rate, 3)
    # Select the heaviest combined motion/impact subwindow, including near its
    # end when the camera starts the candidate mid-point.
    strength = np.array([float(np.mean(merged[(left >= t) & (left < t + short)])) for t in left])
    permitted = left + short <= end + step / 2
    index = (
        int(np.argmax(np.where(permitted, strength, -1)))
        if permitted.any()
        else int(np.argmax(strength))
    )
    begin, finish = float(left[index]), min(float(left[index] + short), end)
    after = hits[(hits >= finish) & (hits < end + CONTEXT_SECONDS)]
    before = hits[(hits < begin) & (hits >= start - CONTEXT_SECONDS)]
    # The next impact may still be part of the same exchange. Follow the
    # short-gap impact train before measuring quiet, with observed bounds.
    post_anchor, post_gap = finish, 0.0
    for event in [*after, times[-1] + step]:
        post_gap = event - post_anchor
        if post_gap >= 0.90:
            break
        post_anchor = event
    post_gap = float(np.clip(post_gap, 0, CONTEXT_SECONDS))
    fallback_start = max(start - CONTEXT_SECONDS, times[0] - step)
    pre_gap = float(
        np.clip(begin - (before[-1] if len(before) else fallback_start), 0, CONTEXT_SECONDS)
    )
    next_mask = (times >= post_anchor) & (times < post_anchor + 1.5)
    solid_main = observed & ((a + b) / 2 > 0.33)
    display = (times >= begin) & (times < finish)
    a_peak, b_peak = np.max(a[display]), np.max(b[display])
    paired = observed[in_window]
    motion = bilateral[in_window]
    return {
        "peak_exchange_energy": float(strength[index]),
        "peak_exchange_hits_per_s": float(hit_rate[index]),
        "max_local_hit_rate": float(hit_rate[permitted].max())
        if permitted.any()
        else float(hit_rate.max()),
        "peak_exchange_time_fraction": float((begin - start) / (end - start)),
        "peak_exchange_bilateral_peak": float(motion.max()),
        "peak_exchange_bilateral_spikiness": float(motion.max() / (0.33 + np.mean(motion))),
        "peak_exchange_side_balance": float(min(a_peak, b_peak) / max(a_peak, b_peak, 1e-6)),
        "post_exchange_pause_s": post_gap,
        "pre_exchange_pause_s": pre_gap,
        "post_exchange_moving_share": float(solid_main[next_mask].mean())
        if next_mask.any()
        else 0.0,
        "post_exchange_motion_support": float(observed[next_mask].mean())
        if next_mask.any()
        else 0.0,
        "in_window_bilateral_observed_share": float(paired.mean()),
        "pre_exchange_lookbehind_s": float(min(CONTEXT_SECONDS, begin - times[0])),
        "post_exchange_lookahead_s": float(max(0, min(CONTEXT_SECONDS, times[-1] - finish))),
    }


def longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def per_side(track, label, normalizers, axis_inverse, axis_visible, fps, start, end):
    seen = np.isfinite(track[:, :, :3]).all(axis=2)
    xy = track[:, :, :2]
    speed = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=2) * fps / normalizers
    speed[0] = np.nan
    speed[speed > 4.5] = np.nan
    grid = np.arange(len(track)) / fps + start
    valid_center = (grid >= start) & (grid < end)
    result = {}
    for i, name in enumerate(SIDES):
        defined = seen[valid_center, i]
        center = xy[valid_center, i][defined] / normalizers[i]
        if axis_visible[i]:
            center = center @ axis_inverse[i].T
        pace = speed[valid_center, i]
        eligible = np.isfinite(pace)
        active = eligible & (pace >= 0.28)
        # Return to similar body position after one second or more. A
        # persistent setup is different evidence from a strong one-off swing.
        enough = len(center) >= 4
        direction = np.linalg.norm(np.diff(center, axis=0), axis=1) if enough else np.empty(0)
        if enough:
            delta = np.linalg.norm(center[:, None] - center[None, :], axis=2)
            t = grid[valid_center][defined]
            separation = (t[:, None] - t[None, :] >= 1.0) & (t[:, None] - t[None, :] <= 3.0)
            recurrent = float((delta[separation] < 0.12).mean()) if separation.any() else 0.0
            spread = float(
                np.linalg.norm(
                    np.quantile(center, 0.90, axis=0) - np.quantile(center, 0.10, axis=0)
                )
            )
        else:
            recurrent, spread = 0.0, 0.0
        prefix = f"body_{label}_{name}_"
        result.update(
            {
                prefix + "coverage": float(defined.mean()),
                prefix + "position_return_1_to_3s": recurrent,
                prefix + "p80_extent_bh": spread,
                prefix + "step_p90_bh_s": float(np.quantile(pace[eligible], 0.90))
                if eligible.any()
                else 0.0,
                prefix + "step_fast_share": float(active.sum() / max(1, eligible.sum())),
                prefix + "quiet_streak_s": longest_run(eligible & (pace <= 0.18)) / fps,
                prefix + "position_net_path_ratio": (
                    float(np.linalg.norm(center[-1] - center[0]) / max(0.05, direction.sum()))
                    if enough
                    else 0.0
                ),
            }
        )
    return result


def semantic_values(track, motion, audio, duration, route, calibration, start, end):
    fps = scene_global.FPS
    normalizers = calibration.normalizers
    values = per_side(
        track, "track", normalizers, calibration.axes, calibration.axis_support, fps, start, end
    )
    a, b = max(0.0, start - CONTEXT_SECONDS), min(duration, end + CONTEXT_SECONDS)
    left, right = np.ceil(np.array([a, b]) * fps).astype(int)
    times = np.arange(left, min(right, len(motion))) / fps
    local = motion[left:right]
    in_window = (times >= start) & (times < end)
    if route == RECTIFIED:
        support = np.ones(len(times), dtype=bool)
        first, second, backdrop = local.T
    else:
        # Full-frame flow has no table-end label. Only the paired hip steps in
        # the measured interval are supported, exactly as in the original feature.
        first, second = np.full((2, len(times)), np.nan)
        center = track[:, :, :2]
        velocity = np.linalg.norm(np.diff(center, axis=0, prepend=center[:1]), axis=2)
        velocity = velocity / normalizers * fps
        velocity[(velocity > 4.5) | (velocity < 0)] = np.nan
        matches = np.flatnonzero(in_window)
        count = min(len(matches), len(velocity))
        first[matches[:count]], second[matches[:count]] = velocity[:count].T
        support = np.isfinite(first) & np.isfinite(second)
        backdrop = local[:, 1]
    hits = audio.peaks[(audio.peaks >= a) & (audio.peaks < b)]
    values.update(exchange(times, first, second, hits, start, end))
    effective = in_window & support
    main = np.minimum(first[effective], second[effective])
    values.update(
        relative_backdrop_motion_p90=float(np.quantile(backdrop[in_window], 0.90)),
        relative_backdrop_to_pair_p90=float(
            np.quantile(backdrop[effective], 0.90) / (0.22 + np.quantile(main, 0.90))
        )
        if effective.any()
        else 0.0,
        table_geometry_reliable=float(route == RECTIFIED),
        pose_axis_support_min=float(min(calibration.axis_support)),
        window_seconds=float(end - start),
    )
    return values
