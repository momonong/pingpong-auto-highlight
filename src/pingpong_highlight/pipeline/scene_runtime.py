"""Apply a validated V5 model to Studio candidates before reel selection."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import (
    scene_audio,
    scene_cadence,
    scene_features,
    scene_pose,
    scene_ranker,
    scene_vision,
)
from pingpong_highlight.pipeline.media import MediaError
from pingpong_highlight.pipeline.models import MediaInfo, PointCandidate

MODEL_RELATIVE_PATH = Path("models/v5_scene_ranker.npz")


def _feature_spans(candidate: PointCandidate, duration: float):
    left, right = candidate.start, candidate.end
    if right - left < 5:
        left = min(max(0.0, (left + right) * 0.5 - 2.5), max(0.0, duration - 5))
        right = min(duration, left + 5)
    count = max(1, int(np.ceil((right - left) / 13)))
    boundaries = np.linspace(left, right, count + 1)
    return list(pairwise(boundaries))


def _bound_calibration(source: Path, model: dict) -> tuple[np.ndarray, tuple[float, float]] | None:
    geometry = model.get("calibration", {})
    before = source.stat()
    if before.st_size not in {size for size, _, _ in geometry.values()}:
        return None
    with source.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise MediaError("The source changed while verifying V5 table calibration")
    return geometry[sha][1:] if sha in geometry else None


def apply(
    source: Path,
    media: MediaInfo,
    candidates: list[PointCandidate],
    model: dict,
    *,
    table_corners: np.ndarray | None = None,
) -> list[PointCandidate]:
    if not candidates:
        return []
    if not media.has_audio or media.duration < 5:
        raise MediaError("V5 requires a recording with an audio track and at least five seconds")
    known = _bound_calibration(source, model)
    table = table_corners if table_corners is not None else (known[0] if known else None)
    if table is None:
        table = scene_vision.infer_table(source, media.duration)
    batches = [_feature_spans(c, media.duration) for c in candidates]
    spans = [span for batch in batches for span in batch]
    extra = {}
    use_cuda = False
    if "cadence" in model:
        try:
            detector = scene_pose.PoseDetector(model["pose_weights"])
            poses = detector.track(source, media, table, spans)
            use_cuda = detector.device == "cuda"
        except RuntimeError as error:
            raise MediaError(f"V5 player pose extraction failed: {error}") from error
        peaks = scene_cadence.impact_peaks(source, media)
        cadence, regularity = zip(
            *(scene_cadence.window(peaks, start, end, media.duration) for start, end in spans),
            strict=True,
        )
        extra.update(
            pose=np.stack([scene_pose.window(poses, start, end) for start, end in spans]),
            cadence=np.stack(cadence),
            regularity=np.asarray(regularity),
        )
    envelope = scene_audio.band_envelope(source)
    center, scale = known[1] if known else scene_audio.session_standardize([envelope])[0]
    acoustic = scene_audio.normalize(envelope, center, scale)
    flow = scene_vision.track(source, media.rotation, table, cuda=use_cuda)
    flow_scale = scene_features.motion_scale(flow)
    features = np.stack(
        [
            scene_features.extract(acoustic, flow, flow_scale, start, end, media.duration)[0]
            for start, end in spans
        ]
    )
    decisions = scene_ranker.predict(model, features, **extra)

    result = []
    offset = 0
    for candidate, spans in zip(candidates, batches, strict=True):
        indices = np.arange(offset, offset + len(spans))
        admitted = indices[decisions.admitted[indices]]
        if len(admitted):
            i = admitted[np.argmax(decisions.quality[admitted])]
            start, end = spans[i - offset]
            # Use the verified match subinterval for extended proposals. Padding
            # introduced for short-feature windows never changes reel boundaries.
            if len(spans) == 1:
                start, end = candidate.start, candidate.end
            ranked = replace(
                candidate,
                start=float(start),
                end=float(end),
                score=float(decisions.quality[i]) / 10,
                scene_type="match_play",
                scene_admitted=True,
                scene_match_probability=float(decisions.probabilities[i, 0]),
                scene_cadence_filtered=False,
            )
        else:
            i = indices[np.argmax(decisions.probabilities[indices, 0])]
            ranked = replace(
                candidate,
                score=0.0,
                scene_admitted=False,
                scene_type=scene_ranker.CLASSES[decisions.scene[i]],
                scene_match_probability=float(decisions.probabilities[i, 0]),
                scene_cadence_filtered=bool(decisions.cadence_filtered[i]),
            )
        result.append(ranked)
        offset += len(spans)
    return result
