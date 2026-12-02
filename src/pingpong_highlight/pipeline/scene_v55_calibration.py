"""Observe both playing ends and fixed camera regions on the input recording."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pingpong_highlight.pipeline import scene_pose
from pingpong_highlight.pipeline.media import SceneInputUnavailable

WIDTH, HEIGHT = scene_pose.WIDTH, scene_pose.HEIGHT
FPS = 4
MAX_PLAYERS = 16
MAX_GAP_SECONDS = 1.0
MISSING_COST = 1.40
MIN_AXIS_SINE = 0.40


VALUE_COLUMNS = (
    "hip_x_px",
    "hip_y_px",
    "box_height_px",
    "confidence",
    "stance_bh",
    "ankle_mid_x_px",
    "ankle_mid_y_px",
)


def candidates(result):
    """Keep every ranked pose candidate until table-side and identity assignment."""
    points = result["keypoints"].detach().cpu().numpy()[:, :, :2]
    reliability = result["keypoints_scores"].detach().cpu().numpy()
    scores = result["scores"].detach().cpu().numpy()
    boxes = result["boxes"].detach().cpu().numpy()
    raw = np.full((MAX_PLAYERS, len(VALUE_COLUMNS)), np.nan, np.float32)
    for i, (joint, quality, score, box) in enumerate(
        zip(points, reliability, scores, boxes, strict=True)
    ):
        height = box[3] - box[1]
        if score < 0.63 or height < 23:
            continue
        hips = joint[11:13].mean(axis=0)
        if quality[11:13].min() < 1.0:
            hips = np.asarray([(box[0] + box[2]) / 2, box[1] + 0.60 * height])
        raw[i, :4] = [*hips, height, score]
        ankles = joint[15:17]
        if (
            quality[15:17].min() >= 1.1
            and np.all(ankles >= 2)
            and np.all(ankles < [WIDTH - 2, HEIGHT - 3])
        ):
            raw[i, 4] = np.linalg.norm(ankles[0] - ankles[1]) / height
            raw[i, 5:7] = ankles.mean(axis=0)
    return raw


def associate(frames, anchors, fps):
    """Assign unique candidates to the two ends, retaining continuity through short gaps."""
    result = np.full((len(frames), 2, len(VALUE_COLUMNS)), np.nan, np.float32)
    previous = np.full((2, 3), np.nan)
    last = np.full(2, -1 - round(fps * MAX_GAP_SECONDS))
    for i, frame in enumerate(frames):
        usable = frame[np.isfinite(frame[:, :4]).all(axis=1)]
        if not len(usable):
            continue
        count = len(usable)
        offset = (usable[None, :, :2] - anchors[:, None, :2]) / anchors[:, None, 3:5]
        size = np.log(usable[None, :, 2] / anchors[:, None, 2])
        location_cost = np.sqrt(np.sum(offset**2, axis=2) + (1.55 * size) ** 2)
        cost = location_cost - 0.12 * usable[None, :, 3]
        age = (i - last) / fps
        active = age <= MAX_GAP_SECONDS
        if active.any():
            shifts = np.linalg.norm(usable[None, :, :2] - previous[active, None, :2], axis=2)
            height = np.maximum(np.sqrt(usable[None, :, 2] * previous[active, None, 2]), 70.0)
            height_change = np.abs(np.log(usable[None, :, 2] / previous[active, None, 2]))
            normalized = shifts / height / (0.24 + 0.68 * age[active, None])
            cost[active] += 0.34 * np.minimum(normalized, 3.0) + 0.34 * height_change
        # Each side has a separate missing state. A detection can belong to at most one side.
        choices = np.pad(cost, ((0, 0), (0, 1)), constant_values=MISSING_COST)
        joint = choices[0, :, None] + choices[1, None, :]
        diagonal = np.arange(count)
        joint[diagonal, diagonal] = np.inf
        sides = np.unravel_index(joint.argmin(), joint.shape)
        for side, index in enumerate(sides):
            if index < count:
                result[i, side] = usable[index]
                previous[side] = usable[index, :3]
                last[side] = i
    return result


def apparent_axes(corners):
    """Image-space decomposition along end edges and the direction toward the opposite end."""
    lateral = np.asarray([corners[1] - corners[0], corners[2] - corners[3]])
    longitudinal = corners[2:4].mean(axis=0) - corners[0:2].mean(axis=0)
    lateral_lengths = np.linalg.norm(lateral, axis=1)
    depth = np.linalg.norm(longitudinal)
    inverse = np.zeros((2, 2, 2))
    reliability = np.zeros(2)
    if depth < 12 or depth < 0.13 * lateral_lengths.mean():
        return inverse, reliability
    for side, direction in enumerate((1, -1)):
        if lateral_lengths[side] < 12:
            continue
        unit_vectors = np.column_stack(
            (lateral[side] / lateral_lengths[side], direction * longitudinal / depth)
        )
        sine = abs(np.linalg.det(unit_vectors))
        if sine >= MIN_AXIS_SINE:
            inverse[side] = np.linalg.inv(unit_vectors)
            reliability[side] = sine
    return inverse, reliability


def source_scale(track, full_box_priors):
    """Fix each camera-end height from near-complete supported detections when available."""
    height = track[:, :, 2]
    selected = (
        np.isfinite(track[:, :, 5:7]).all(axis=2)
        & (track[:, :, 3] >= 0.80)
        & (height >= 0.62 * full_box_priors)
        & (height <= 1.48 * full_box_priors)
    )
    count = selected.sum(axis=0)
    scales = full_box_priors.astype(float, copy=True)
    for side in range(2):
        if count[side] >= 12:
            scales[side] = np.median(height[selected[:, side], side])
    return scales, count


@dataclass(frozen=True)
class PlayerCalibration:
    anchors: np.ndarray
    normalizers: np.ndarray
    axes: np.ndarray
    axis_support: np.ndarray
    evidence: dict


@dataclass(frozen=True)
class _Mode:
    center: np.ndarray
    selected: np.ndarray
    present: np.ndarray
    support: float


def orient_table(assessment):
    """Put the nearer table end first on the display clock."""
    corners = assessment.corners
    if corners is None:
        return assessment
    ends = corners.reshape(2, 2, 2)
    mid = ends.mean(axis=1)
    lengths = np.linalg.norm((ends[:, 0] - ends[:, 1]) * [WIDTH, HEIGHT], axis=1)
    near = int(np.argmax(lengths if max(lengths) > 1.12 * min(lengths) else mid[:, 1]))
    return replace(assessment, corners=np.roll(corners, -2 * near, axis=0))


def _pose_modes(frames):
    # The measurement space preserves image position and apparent box height.
    # Choose one candidate per frame so a crowded frame cannot inflate support.
    eligible = np.isfinite(frames[:, :, :4]).all(axis=2)
    eligible &= (frames[:, :, 0] > 0.045 * WIDTH) & (frames[:, :, 0] < 0.955 * WIDTH)
    seeds = np.unique(np.round(frames[eligible, :3] / 5) * 5, axis=0)
    modes = []
    frame_ids = np.arange(len(frames))
    for seed in seeds:
        scale = np.maximum([0.24 * seed[2], 0.19 * seed[2]], [22.0, 15.0])
        distance = np.linalg.norm((frames[:, :, :2] - seed[:2]) / scale, axis=2)
        height = 1.6 * np.log(frames[:, :, 2] / seed[2])
        cost = np.where(eligible, np.hypot(distance, height), np.inf)
        index = np.argmin(cost, axis=1)
        present = cost[frame_ids, index] <= 1.02
        if present.sum() < max(4, len(frames) * 0.17):
            continue
        positions = frames[frame_ids[present], index[present], :3]
        modes.append(_Mode(np.median(positions, axis=0), index, present, float(present.mean())))
    retained = []
    for mode in sorted(modes, key=lambda item: -item.support):
        center = mode.center
        if all(
            np.linalg.norm((center[:2] - other.center[:2]) / [1.0, 1.4])
            > max(20.0, 0.25 * min(center[2], other.center[2]))
            or abs(np.log(center[2] / other.center[2])) > 0.45
            for other in retained
        ):
            retained.append(mode)
        if len(retained) == MAX_PLAYERS:
            break
    return retained


def _pair_score(first, second, ends):
    p, q = first.center, second.center
    distance = np.linalg.norm((p[:2] - q[:2]) / [WIDTH, HEIGHT])
    paired = (first.present & second.present & (first.selected != second.selected)).mean()
    if distance < 0.14 or paired < 0.15:
        return None
    middle = (p[:2] + q[:2]) / [2 * WIDTH, 2 * HEIGHT]
    center_offset = np.linalg.norm(middle - [0.5, 0.54])
    salience = np.sqrt(p[2] * q[2]) / HEIGHT
    balance = (first.support + second.support) / 2
    score = 1.25 * paired + 0.5 * balance + 0.48 * salience + 0.42 * min(distance, 0.58)
    if ends is None:
        return score - 0.85 * center_offset
    player = np.stack([p, q])
    offset = (player[:, :2] - ends[:, :2]) / np.maximum(ends[:, 2:3], 30.0)
    assigned_distance = np.linalg.norm(offset, axis=1)
    if assigned_distance.max() > 2.0:
        return None
    direction = ends[1, :2] - ends[0, :2]
    projected = np.dot(q[:2] - p[:2], direction) / np.dot(direction, direction)
    if projected < 0.25:
        return None
    return score - 0.66 * float(assigned_distance.mean())


def _fixed_regions(modes, frames):
    rows = np.arange(len(frames))
    anchors = []
    for mode in modes:
        positions = frames[rows[mode.present], mode.selected[mode.present], :3]
        hip_x, hip_y, height = mode.center
        extent = np.quantile(np.abs(positions[:, :2] - mode.center[:2]), 0.90, axis=0)
        spread_x = max(27.0, 0.44 * height, 1.55 * extent[0])
        spread_y = max(18.0, 0.23 * height, 1.55 * extent[1])
        anchors.append([hip_x, hip_y, height, spread_x, spread_y])
    return np.asarray(anchors, dtype=float)


def calibrate(detections, assessment, sample_indices):
    frames = detections[sample_indices]
    modes = _pose_modes(frames)
    ends = scene_pose._anchors(assessment.corners) if assessment.corners is not None else None
    pairs = []
    for first in modes:
        for second in modes:
            if first is second:
                continue
            if ends is None and tuple(first.center) >= tuple(second.center):
                continue
            score = _pair_score(first, second, ends)
            if score is not None:
                pairs.append((score, first, second))
    if not pairs:
        raise SceneInputUnavailable(
            "V5.5 could not establish two playing ends from observed person poses"
        )
    pairs.sort(key=lambda pair: -pair[0])
    score, first, second = pairs[0]
    if ends is None:
        winner = np.stack([first.center, second.center])
        for alternative_score, left, right in pairs[1:]:
            if score - alternative_score >= 0.09:
                break
            alternate = np.stack([left.center, right.center])
            if np.max(np.linalg.norm(winner[:, :2] - alternate[:, :2], axis=1)) > 0.13 * WIDTH:
                raise SceneInputUnavailable(
                    "V5.5 could not distinguish two playing ends from nearby players"
                )
        # With no verifiable table quadrilateral, the larger apparent body is
        # nearer. At similar scale, the lower body center determines depth order.
        pair = (first, second)
        if max(winner[:, 2]) > 1.08 * min(winner[:, 2]):
            pair = tuple(sorted(pair, key=lambda mode: -mode.center[2]))
        else:
            pair = tuple(sorted(pair, key=lambda mode: (-mode.center[1], mode.center[0])))
    else:
        pair = (first, second)
    anchors = _fixed_regions(pair, frames)
    tracked = associate(detections, anchors, FPS)
    normalizers, height_count = source_scale(tracked, anchors[:, 2])
    axes, axis_support = np.zeros((2, 2, 2)), np.zeros(2)
    if assessment.corners is not None:
        axes, axis_support = apparent_axes(assessment.corners * [WIDTH, HEIGHT])
    evidence = {
        "player_calibration": "table-ends-and-poses"
        if ends is not None
        else "persistent-paired-poses",
        "player_sample_fps": FPS,
        "player_calibration_samples": len(frames),
        "player_calibration_times_s": (sample_indices / FPS).tolist(),
        "camera_anchors_near_far_px": anchors.tolist(),
        "player_normalizers_near_far_px": normalizers.tolist(),
        "player_anchor_support": [mode.support for mode in pair],
        "player_pair_support": float(
            (first.present & second.present & (first.selected != second.selected)).mean()
        ),
        "player_normalizer_pose_count": height_count.tolist(),
        "table_axes_support": axis_support.tolist(),
        "table_corners": assessment.corners.tolist() if assessment.corners is not None else None,
    }
    return PlayerCalibration(anchors, normalizers, axes, axis_support, evidence)
