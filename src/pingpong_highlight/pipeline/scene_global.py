"""Fallback audio, arm-velocity and optical-flow features without table geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import scene_audio, scene_pose, scene_vision
from pingpong_highlight.pipeline.media import MediaError
from pingpong_highlight.pipeline.models import MediaInfo

TRACE_VERSION = "v5.1-global-pose-entropy-1"
VERSION = "v5.1-global-pose-entropy-context-2"
STANCE_VERSION = "v5.1-global-pose-stance-3"
FPS, WIDTH, HEIGHT = 4, 480, 272
CONTEXT_SEC = 12.0
CORE_FEATURES = (
    "impact_rate",
    "context_impact_rate",
    "excess_impact_rate",
    "median_interval",
    "context_interval",
    "interval_variability",
    "context_interval_variability",
    "relative_interval_variability",
    "transient_snr_p25",
    "transient_snr_median",
    "transient_snr_p90",
    "contextual_energy_median",
    "contextual_energy_p90",
    "contextual_energy_p98",
    "longest_impact_streak",
    "first_impact_pause",
    "long_gap_fraction",
    "global_flow_p50",
    "global_flow_p90",
    "localized_flow_p90",
    "flow_spatial_entropy",
    "flow_entropy_iqr",
    "flow_direction_entropy",
    "dynamic_tile_share",
    "low_motion_share",
    "context_motion_p50",
    "angular_velocity_p50",
    "angular_velocity_p90",
    "angular_velocity_p98",
    "angular_activity_share",
    "second_player_activity_share",
    "wrist_travel_p75",
    "angular_repetition",
    "angular_pause_share",
    "body_visibility",
    "second_player_visibility",
    "context_angular_activity_share",
    "relative_angular_activity",
    "impact_and_arm_alignment",
    "camera_flow_p90",
)
FEATURES = (
    *CORE_FEATURES,
    "long_context_exchange_run",
    "long_context_steady_bin_share",
    "long_context_reset_rate",
    "long_context_interval_mad",
    "candidate_reset_differential",
)
_PAIR_MOTION = ("speed", "separation_change", "high_drift", "low_drift", "seen")
STANCE_FEATURES = CORE_FEATURES + tuple(
    f"{scope}_pair_{feature}" for scope in ("window", "nearby") for feature in _PAIR_MOTION
)
FEATURE_SCHEMAS = {TRACE_VERSION: CORE_FEATURES, VERSION: FEATURES, STANCE_VERSION: STANCE_FEATURES}


@dataclass(frozen=True)
class GlobalTrack:
    motion: np.ndarray
    pose: np.ndarray


def _entropy(values: np.ndarray) -> float:
    total = values.sum()
    if total <= 1e-8:
        return 0.0
    probabilities = values[values > 0] / total
    return float(-np.sum(probabilities * np.log(probabilities)) / np.log(max(len(values), 2)))


class OpticalMotion:
    def __init__(self):
        import cv2

        self.cv = cv2
        self.previous = None
        self.engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def step(self, image: np.ndarray) -> np.ndarray:
        gray = self.cv.cvtColor(
            self.cv.resize(image, (256, 144), interpolation=self.cv.INTER_AREA),
            self.cv.COLOR_RGB2GRAY,
        )
        previous, self.previous = self.previous, gray
        if previous is None:
            return np.zeros(6, dtype=np.float32)
        raw = self.engine.calc(previous, gray, None)
        pan = np.median(raw[::4, ::4].reshape(-1, 2), axis=0)
        residual = raw - pan
        intensity = np.linalg.norm(residual, axis=2)
        eligible = (self.cv.absdiff(previous, gray) >= 7) & (intensity >= 0.42)
        energy = np.where(eligible, np.minimum(intensity, 12.0), 0)
        tiles = energy.reshape(9, 16, 16, 16).mean(axis=(1, 3)).ravel()
        active_flow = residual[eligible]
        direction = np.arctan2(active_flow[:, 1], active_flow[:, 0])
        bins, _ = np.histogram(direction, bins=8, range=(-np.pi, np.pi), weights=energy[eligible])
        return np.asarray(
            [
                energy.mean(),
                np.quantile(tiles, 0.90),
                _entropy(tiles),
                _entropy(bins),
                float((tiles >= 0.15).mean()),
                np.linalg.norm(pan),
            ],
            dtype=np.float32,
        )


def _players(result) -> np.ndarray:
    confidence = result["scores"].detach().cpu().numpy()
    boxes = result["boxes"].detach().cpu().numpy()
    points = result["keypoints"].detach().cpu().numpy()[:, :, :2]
    reliable = result["keypoints_scores"].detach().cpu().numpy()
    candidates = []
    for score, box, joint, keep in zip(confidence, boxes, points, reliable, strict=True):
        if score < 0.63:
            continue
        x, y = (box[:2] + box[2:]) / np.array([2 * WIDTH, 2 * HEIGHT])
        size = float((box[3] - box[1]) / HEIGHT)
        if not 0.12 < x < 0.88 or size < 0.11:
            continue
        shoulder, elbow, wrist, hips = (joint[k : k + 2] for k in (5, 7, 9, 11))
        upper, lower = shoulder - elbow, wrist - elbow
        direction = np.arccos(
            np.clip(
                np.sum(upper * lower, axis=1)
                / np.maximum(np.linalg.norm(upper, axis=1) * np.linalg.norm(lower, axis=1), 1e-3),
                -1,
                1,
            )
        )
        reliable_arm = np.min(np.stack((keep[5:7], keep[7:9], keep[9:11])), axis=0) > 1
        body = max(float(np.linalg.norm(shoulder.mean(axis=0) - hips.mean(axis=0))), 12)
        hands = (wrist - shoulder.mean(axis=0)) / body
        hands[~reliable_arm] = np.nan
        direction[~reliable_arm] = np.nan
        priority = score * np.sqrt(size) / (0.4 + abs(x - 0.5))
        candidates.append((priority, np.r_[x, y, size, direction, hands.ravel()]))
    selected = sorted(candidates, key=lambda row: -row[0])[:2]
    result = np.full((2, 9), np.nan, dtype=np.float32)
    for index, (_, vector) in enumerate(selected):
        result[index] = vector
    return result


def track(
    source: Path,
    media: MediaInfo,
    spans: list[tuple[float, float]],
    detector: scene_pose.PoseDetector,
) -> GlobalTrack:
    count = int(np.ceil(media.duration * FPS)) + 6
    active = np.zeros(count, dtype=bool)
    for start, end in spans:
        a = max(0, int((start - CONTEXT_SEC) * FPS))
        b = min(count, int(np.ceil((end + CONTEXT_SEC) * FPS)))
        active[a:b] = True
    cv = OpticalMotion()
    motion, frames, indices = [], [], []
    pose = np.full((count, 2, 9), np.nan, dtype=np.float32)

    def flush():
        images = detector.torch.as_tensor(np.stack(frames), device=detector.device)
        images = images.permute(0, 3, 1, 2).float().div_(255)
        with detector.torch.inference_mode():
            values = detector.model(list(images))
        pose[indices] = np.stack([_players(item) for item in values])
        frames.clear()
        indices.clear()

    for index, frame in enumerate(
        scene_vision.view_frames(
            source,
            media.rotation,
            cuda=detector.device == "cuda",
            width=WIDTH,
            height=HEIGHT,
            fps=FPS,
            color=True,
        )
    ):
        motion.append(cv.step(frame))
        if index < count and active[index]:
            frames.append(frame)
            indices.append(index)
            if len(frames) == 8:
                flush()
    if frames:
        flush()
    if abs(len(motion) / FPS - media.duration) > 0.75:
        raise MediaError("Global V5.1 features do not cover the original recording")
    return GlobalTrack(np.stack(motion), pose[: len(motion)])


def _quantile(values, percentiles):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, percentiles) if len(finite) else np.zeros(len(percentiles))


def _velocity(pose):
    previous = pose[:-1]
    current = pose[1:].copy()
    direct = np.nansum(np.linalg.norm(current[:, :, :2] - previous[:, :, :2], axis=2), axis=1)
    crossed = np.nansum(np.linalg.norm(current[:, ::-1, :2] - previous[:, :, :2], axis=2), axis=1)
    swap = np.isfinite(previous[:, :, 0]).all(axis=1) & np.isfinite(current[:, :, 0]).all(axis=1)
    swap &= crossed < direct
    current[swap] = current[swap, ::-1]
    linked = np.linalg.norm(current[:, :, :2] - previous[:, :, :2], axis=2) < 0.22
    delta = np.abs(current[:, :, 3:5] - previous[:, :, 3:5]) * FPS
    hand = (current[:, :, 5:9] - previous[:, :, 5:9]).reshape(-1, 2, 2, 2)
    travel = np.linalg.norm(hand, axis=3) * FPS
    return np.where(linked[:, :, None], delta, np.nan), np.where(linked[:, :, None], travel, np.nan)


def _max_velocity(angles):
    return np.max(np.nan_to_num(angles), axis=(1, 2))


def _repetition(angles):
    peak = np.minimum(_max_velocity(angles), 9.0)
    signal = peak - peak.mean() if len(peak) else peak
    energy = float(np.dot(signal, signal))
    if energy < 1e-5:
        return 0.0
    return max(
        (
            float(np.dot(signal[lag:], signal[:-lag]) / energy)
            for lag in range(2, min(len(signal) // 3, 13))
        ),
        default=0.0,
    )


def context_cadence(peaks, start, end, duration):
    left, right = max(0, start - 35.0), min(duration, end + 35.0)
    first, last = np.searchsorted(peaks, [left, right])
    nearby = peaks[first:last]
    if len(nearby) < 2:
        return np.zeros(5, dtype=np.float32)
    gaps = np.diff(nearby)
    blocks = np.split(nearby, np.flatnonzero((gaps < 0.18) | (gaps > 1.25)) + 1)
    longest = max(points[-1] - points[0] for points in blocks)
    duration_long = max(right - left, 0.1)

    bin_edges = np.linspace(left, right, max(1, round(duration_long / 6.0)) + 1)
    groups = np.split(nearby, np.searchsorted(nearby, bin_edges[1:-1]))
    steady = 0
    for group in groups:
        intervals = np.diff(group)
        if len(intervals) >= 4 and np.all((intervals >= 0.18) & (intervals <= 1.25)):
            steady += float(np.median(np.abs(intervals - np.median(intervals))) <= 0.20)
    rhythm = gaps[(gaps >= 0.18) & (gaps <= 1.25)]
    mad = np.median(np.abs(rhythm - np.median(rhythm))) if len(rhythm) else 0.0
    rate = np.count_nonzero(gaps >= 1.8) / duration_long
    middle = (nearby[1:] >= start - 1.0) & (nearby[:-1] <= end + 1.0)
    restart = np.count_nonzero((gaps >= 1.8) & middle) / max(end - start + 2, 0.1)
    return np.asarray([longest / duration_long, steady / len(groups), rate, mad, restart - rate])


def _pair_motion(poses):
    observed = np.isfinite(poses[:, :, :3]).all(axis=(1, 2))
    paired = poses[observed, :, :3]
    if len(paired) < 6:
        return [0.0] * len(_PAIR_MOTION)
    separation = np.median(np.abs(paired[:, 0, :2] - paired[:, 1, :2]), axis=0)
    # A clip's dominant image-space separation axis gives the same player order
    # even when detection confidence changes. This also supports end-on cameras.
    ordering = np.argsort(paired[:, :, int(separation.argmax())], axis=1)
    players = np.take_along_axis(paired, ordering[:, :, None], axis=1)
    height = np.maximum(np.median(players[:, :, 2], axis=0), 0.1)
    between = (players[:, 1, :2] - players[:, 0, :2]) / np.sqrt(np.prod(height))
    variation = np.ptp(np.quantile(between, [0.1, 0.9], axis=0), axis=0)
    positions = players[:, :, :2] / height[None, :, None]
    consecutive = np.diff(np.flatnonzero(observed)) == 1
    velocity = np.linalg.norm(np.diff(positions, axis=0)[consecutive], axis=-1)
    excursions = np.ptp(np.quantile(positions, [0.1, 0.9], axis=0), axis=0)
    drift = np.linalg.norm(excursions, axis=-1)
    return [
        float(velocity.mean()) if len(velocity) else 0.0,
        float(np.linalg.norm(variation)),
        float(drift.max()),
        float(drift.min()),
        float(observed.mean()),
    ]


def stance_window(trace, start, end):
    a, b = round(start * FPS), round(end * FPS)
    nearby = 10 * FPS
    return _pair_motion(trace.pose[a:b]) + _pair_motion(trace.pose[max(0, a - nearby) : b + nearby])


def window(audio, trace, scale, start, end, duration, angles, travel, *, schema=VERSION):
    acoustic = scene_audio.section(audio, start, end, duration)
    impacts = acoustic["hits"]
    gaps = np.diff(impacts)
    blocks = np.diff(np.r_[0, np.flatnonzero(gaps > 1.1) + 1, len(impacts)])
    a, b = map(int, np.ceil(np.asarray([start, end]) * FPS))
    left, right = (
        max(0, a - int(CONTEXT_SEC * FPS)),
        min(len(trace.motion), b + int(CONTEXT_SEC * FPS)),
    )
    local = trace.motion[a:b]
    if not len(local):
        raise ValueError("V5.1 fallback window has no original frames")
    body = trace.pose[a:b]
    wrist, arm = travel[a:b], angles[a:b]
    context_velocity = _max_velocity(angles[left:right])
    local_velocity = _max_velocity(arm)
    context_active = float(np.mean(context_velocity >= 2.4))
    active = float(np.mean(local_velocity >= 2.4))
    hit_indices = np.clip(np.rint(impacts * FPS).astype(int) - a, 0, len(local_velocity) - 1)
    sync = [np.max(local_velocity[max(0, idx - 1) : idx + 2]) for idx in hit_indices]
    features = [
        acoustic["density"],
        acoustic["context_density"],
        acoustic["density"] - acoustic["context_density"],
        acoustic["gap_median"],
        acoustic["gap_context_median"],
        np.log1p(25 * (acoustic["rhythm_variance"] or 0)),
        np.log1p(25 * (acoustic["context_rhythm_variance"] or 0)),
        acoustic["relative_variance"],
        *acoustic["peak_snr_quantiles"],
        *acoustic["energy_quantiles"][1:],
        blocks.max() / max(end - start, 0.25),
        acoustic["pause"],
        float((gaps >= 1.28).mean()) if len(gaps) else 0.0,
        *np.quantile(local[:, 0] / scale[0], [0.50, 0.90]),
        np.quantile(local[:, 1] / scale[1], 0.90),
        local[:, 2].mean(),
        np.ptp(np.quantile(local[:, 2], [0.25, 0.75])),
        local[:, 3].mean(),
        local[:, 4].mean(),
        float((local[:, 0] < 0.2 * scale[0]).mean()),
        np.median(trace.motion[left:right, 0] / scale[0]),
        *_quantile(arm.ravel(), [0.50, 0.90, 0.98]),
        active,
        float(np.mean(np.min(np.max(np.nan_to_num(arm), axis=2), axis=1) >= 2.4)),
        _quantile(wrist.ravel(), [0.75])[0],
        _repetition(arm),
        float(np.mean(local_velocity < 1.1)),
        float(np.isfinite(body[:, :, 0]).mean()),
        float(np.isfinite(body[:, :, 0]).all(axis=1).mean()),
        context_active,
        active - context_active,
        float(np.mean(np.asarray(sync) >= 2.4)) if len(sync) else 0.0,
        np.quantile(local[:, 5], 0.90),
    ]
    if schema == STANCE_VERSION:
        features.extend(stance_window(trace, start, end))
    elif schema == VERSION:
        features.extend(context_cadence(audio.peaks, start, end, duration))
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (len(FEATURE_SCHEMAS[schema]),) or not np.isfinite(result).all():
        raise ValueError("V5.1 fallback inputs do not match the model schema")
    return result


def prepare(trace: GlobalTrack):
    scale = np.maximum(np.quantile(trace.motion[:, :2], 0.90, axis=0), 0.02)
    angles, travel = _velocity(trace.pose)
    return (
        scale,
        np.pad(angles, ((1, 0), (0, 0), (0, 0)), constant_values=np.nan),
        np.pad(
            travel,
            ((1, 0), (0, 0), (0, 0)),
            constant_values=np.nan,
        ),
    )
