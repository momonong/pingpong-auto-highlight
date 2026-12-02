"""Measure the frozen V5.5 inputs on an original Studio upload."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import (
    scene_audio,
    scene_cadence,
    scene_features,
    scene_global,
    scene_pose,
    scene_v55_appearance,
    scene_v55_calibration,
    scene_v55_motion,
    scene_v55_table,
    scene_v55_temporal,
    scene_vision,
)
from pingpong_highlight.pipeline.media import MediaError, SceneInputUnavailable
from pingpong_highlight.pipeline.models import MediaInfo

FEATURE_COUNT = 113


@dataclass(frozen=True)
class ExtractedFeatures:
    features: list[dict[str, float]]
    core: np.ndarray
    legacy: list[dict[str, np.ndarray | float]]
    route: str
    calibration: dict
    table: scene_vision.TableAssessment


def _source_pose(source, info, spans, detector, *, global_motion):
    fps = scene_v55_calibration.FPS
    count = int(np.ceil(info.duration * fps)) + 6
    sample_indices = np.linspace(0, max(0, count - 7), min(120, count - 6), dtype=int)
    active = np.zeros(count, dtype=bool)
    active[sample_indices] = True
    for start, end in spans:
        left = max(0, int((start - scene_pose.CONTEXT_SEC) * fps))
        right = int(np.ceil((end + scene_pose.CONTEXT_SEC) * fps))
        active[left:right] = True
    body = np.full((count, scene_v55_calibration.MAX_PLAYERS, 7), np.nan, dtype=np.float32)
    global_pose = np.full((count, 2, 9), np.nan, dtype=np.float32)
    optics = scene_global.OpticalMotion() if global_motion else None
    motion, frames, indices = [], [], []

    def infer():
        torch = detector.torch
        images = torch.as_tensor(np.stack(frames), device=detector.device)
        images = images.permute(0, 3, 1, 2).float().div_(255)
        with torch.inference_mode():
            predictions = detector.model(list(images))
        body[indices] = np.stack([scene_v55_calibration.candidates(item) for item in predictions])
        global_pose[indices] = np.stack([scene_global._players(item) for item in predictions])
        frames.clear()
        indices.clear()

    sequence = scene_vision.view_frames(
        source,
        info.rotation,
        cuda=detector.device == "cuda",
        width=scene_pose.WIDTH,
        height=scene_pose.HEIGHT,
        fps=fps,
        color=True,
    )
    frame_count = 0
    batch_size = 8 if detector.device == "cuda" else 4
    for index, image in enumerate(sequence):
        frame_count = index + 1
        if optics is not None:
            motion.append(optics.step(image))
        if index < count and active[index]:
            frames.append(image)
            indices.append(index)
            if len(frames) == batch_size:
                infer()
    if frames:
        infer()
    if not frame_count or abs(frame_count / fps - info.duration) > 0.75:
        raise MediaError("V5.5 pose and scene motion lack a complete original-frame clock")
    return (
        body[:frame_count],
        sample_indices[sample_indices < frame_count],
        global_pose[:frame_count],
        np.stack(motion) if optics is not None else None,
    )


def _global_motion(source, info, *, use_cuda):
    optics = scene_global.OpticalMotion()
    frames = scene_vision.view_frames(
        source,
        info.rotation,
        cuda=use_cuda,
        width=scene_global.WIDTH,
        height=scene_global.HEIGHT,
        fps=scene_global.FPS,
        color=True,
    )
    return np.asarray([optics.step(frame) for frame in frames], dtype=np.float32)


def extract(
    source: Path,
    info: MediaInfo,
    spans: list[tuple[float, float]],
    *,
    pose_path: Path,
    appearance_path: Path,
    use_cuda: bool,
    table_corners: np.ndarray | None = None,
    fallback_schema: str = scene_global.STANCE_VERSION,
) -> ExtractedFeatures:
    """Return one complete input row per requested half-open original-time interval."""
    if not spans or not all(0 <= start < end <= info.duration for start, end in spans):
        raise MediaError("V5.5 feature windows must be inside the original recording")
    if not info.has_audio:
        raise SceneInputUnavailable("V5.5 requires an audio track for impact and cadence inputs")
    if fallback_schema not in scene_global.FEATURE_SCHEMAS:
        raise MediaError(f"Unknown V5.5 legacy motion schema: {fallback_schema}")
    original_state = source.stat()
    if table_corners is not None:
        corners = np.asarray(table_corners, dtype=float)
        table = scene_vision.assess_corners(corners, 1.0, "provided")
        if table.corners is None:
            raise MediaError("V5.5 received invalid table calibration")
    else:
        table = scene_v55_table.assess(source, info)
    table = scene_v55_calibration.orient_table(table)

    try:
        detector = scene_pose.PoseDetector(pose_path, use_cuda=use_cuda)
    except ImportError as error:
        raise MediaError("V5.5 pose extraction requires Torch and TorchVision") from error
    body, sample_indices, global_pose, raw_global_motion = _source_pose(
        source, info, spans, detector, global_motion=not table.use_geometry
    )
    try:
        players = scene_v55_calibration.calibrate(body, table, sample_indices)
    except SceneInputUnavailable:
        if table.corners is None or table_corners is not None:
            raise
        # A static shape can be present in the image without matching the
        # players. Require source poses to support the table's playing ends.
        table = replace(table, corners=None, confidence=0.0, evidence="playing-ends-unverified")
        players = scene_v55_calibration.calibrate(body, table, sample_indices)
    fallback = not table.use_geometry
    route = scene_v55_temporal.GLOBAL if fallback else scene_v55_temporal.RECTIFIED
    pixels, pixel_evidence = scene_v55_motion.track(
        source, info, players.anchors, use_cuda=use_cuda
    )
    appearance, appearance_evidence = scene_v55_appearance.measure(
        source, info, spans, players.anchors, appearance_path, detector.device
    )
    db = scene_audio.band_envelope(source)
    center, scale = scene_audio.session_standardize([db])[0]
    acoustic = scene_audio.normalize(db, center, scale)
    band = np.power(10.0, np.clip((db - center) / 10, -4, 2))
    peaks = scene_cadence.impact_peaks(source, info)

    global_trace = None
    if fallback:
        if raw_global_motion is None:
            raw_global_motion = _global_motion(source, info, use_cuda=use_cuda)
        if len(raw_global_motion) != len(global_pose):
            raise MediaError("V5.5 global pose and motion clocks disagree")
        global_trace = scene_global.GlobalTrack(raw_global_motion, global_pose)
        poses = global_trace.pose
        pose_fps = scene_global.FPS
        motion = global_trace.motion[:, :2]
        flow, floor = motion[:, 0], 0.02
        global_scale, angles, travel = scene_global.prepare(global_trace)
    else:
        assert table.corners is not None
        poses = detector.track(source, info, table.corners, spans)
        pose_fps = scene_pose.FPS
        projective = scene_vision.track(source, info.rotation, table.corners, cuda=use_cuda)
        motion = projective[:, :3]
        flow, floor = motion[:, :2].mean(axis=1), 0.001
        projective_scale = scene_features.motion_scale(projective)
    body_speeds, wrists, paired = scene_v55_temporal.pose_motion(poses, pose_fps, route)
    temporal_track = (
        acoustic,
        np.clip(flow / max(np.quantile(flow, 0.90), floor), 0, 8),
        pose_fps,
        body_speeds,
        wrists,
        paired,
        band,
        info.duration,
    )
    motion = np.clip(motion / np.maximum(np.quantile(motion, 0.90, axis=0), floor), 0, 8)

    rows, core, legacy = [], [], []
    for (start, end), changes in zip(spans, appearance, strict=True):
        left, right = np.ceil(np.asarray([start, end]) * scene_v55_calibration.FPS - 1e-8).astype(
            int
        )
        observed = scene_v55_calibration.associate(
            body[left:right], players.anchors, scene_v55_calibration.FPS
        )
        temporal = scene_v55_temporal.feature_vector(temporal_track, start, end)
        values = scene_v55_temporal.semantic_values(
            observed, motion, acoustic, info.duration, route, players, start, end
        )
        values.update(
            {
                f"pixel_{key}": value
                for key, value in scene_v55_motion.window_features(pixels, start, end).items()
            }
        )
        values.update(
            zip((f"v53_{key}" for key in scene_v55_temporal.NAMES), temporal, strict=True)
        )
        values.update(scene_v55_motion.context_values(pixels, start, end))
        values.update(
            zip((f"appearance_{key}" for key in scene_v55_appearance.NAMES), changes, strict=True)
        )
        if len(values) != FEATURE_COUNT or not np.isfinite(list(values.values())).all():
            raise MediaError("V5.5 original recording inputs have incomplete feature coverage")
        rows.append({key: float(value) for key, value in values.items()})
        core.append(temporal)

        cadence, regularity = scene_cadence.window(peaks, start, end, info.duration)
        legacy_row = {"cadence": cadence, "regularity": regularity}
        if global_trace is not None:
            legacy_row["global"] = scene_global.window(
                acoustic,
                global_trace,
                global_scale,
                start,
                end,
                info.duration,
                angles,
                travel,
                schema=fallback_schema,
            )
        else:
            legacy_row["projective"] = scene_features.extract(
                acoustic, projective, projective_scale, start, end, info.duration
            )[0]
            legacy_row["pose"] = scene_pose.window(poses, start, end)
        legacy.append(legacy_row)

    evidence = (
        players.evidence
        | pixel_evidence
        | appearance_evidence
        | {
            "route": route,
            "feature_device": detector.device,
            "table_evidence": table.evidence,
            "table_confidence": table.confidence,
            "feature_windows": len(spans),
            "feature_columns": FEATURE_COUNT,
        }
    )
    final_state = source.stat()
    if (original_state.st_ino, original_state.st_size, original_state.st_mtime_ns) != (
        final_state.st_ino,
        final_state.st_size,
        final_state.st_mtime_ns,
    ):
        raise MediaError("The original recording changed during V5.5 measurement")
    return ExtractedFeatures(
        rows, np.asarray(core, dtype=np.float32), legacy, route, evidence, table
    )
