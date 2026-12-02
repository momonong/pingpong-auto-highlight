"""Apply a validated V5 model to Studio candidates before reel selection."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import (
    scene_audio,
    scene_cadence,
    scene_features,
    scene_global,
    scene_pose,
    scene_ranker,
    scene_v55_ranker,
    scene_vision,
)
from pingpong_highlight.pipeline.media import MediaError, SceneInputUnavailable
from pingpong_highlight.pipeline.models import MediaInfo, PointCandidate

MODEL_RELATIVE_PATH = Path("models/v5_scene_ranker.npz")
FALLBACK_MODEL_PATH = Path("models/v5_1_scene_ranker.npz")
PACKAGE_MODEL = Path(__file__).resolve().parents[1] / FALLBACK_MODEL_PATH
V55_MODEL_PATH = Path("models/v5_5_scene_ranker.npz")
PACKAGE_V55_MODEL = Path(__file__).resolve().parents[1] / V55_MODEL_PATH
V55_SHA256 = "c1824e696aec64495eab1d44f5381b05367d5644dede8630c0be168238e8d17e"


@dataclass(frozen=True)
class SceneRanking:
    candidates: list[PointCandidate]
    model: str
    route: str
    table: scene_vision.TableAssessment | None
    details: dict | None = None

    def evidence(self):
        result = {"model_version": self.model, "route": self.route}
        if self.table is not None:
            result.update(
                table_confidence=self.table.confidence,
                table_aspect_ratio=self.table.aspect_ratio,
                table_axis_stretch=self.table.axis_stretch,
                table_evidence=self.table.evidence,
            )
        if self.details:
            result.update(self.details)
        return result


def model_path(data_dir: Path) -> Path | None:
    candidates = (
        data_dir / V55_MODEL_PATH,
        PACKAGE_V55_MODEL,
        data_dir / FALLBACK_MODEL_PATH,
        PACKAGE_MODEL,
        data_dir / MODEL_RELATIVE_PATH,
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _extractor_weight(data_dir: Path, filename: str) -> Path:
    override = data_dir / "models" / filename
    return override if override.is_file() else PACKAGE_V55_MODEL.with_name(filename)


def _measure_v55(source, media, spans, data_dir):
    import torch

    from pingpong_highlight.pipeline import scene_v55_appearance, scene_v55_features

    weights = {
        "pose_path": _extractor_weight(data_dir, scene_pose.FILENAME),
        "appearance_path": _extractor_weight(data_dir, scene_v55_appearance.FILENAME),
    }
    retry_reason = None
    if torch.cuda.is_available():
        try:
            return scene_v55_features.extract(source, media, spans, **weights, use_cuda=True), None
        except torch.cuda.OutOfMemoryError:
            retry_reason = "torch_cuda_out_of_memory"
        except MediaError as error:
            if "CUDA_ERROR_OUT_OF_MEMORY" not in str(error):
                raise
            retry_reason = "ffmpeg_cuda_out_of_memory"
        # The failed extractor has unwound, so its temporary tensors can be released.
        torch.cuda.empty_cache()
        logging.getLogger(__name__).warning("Retrying V5.5 measurement on CPU (%s)", retry_reason)
    return scene_v55_features.extract(source, media, spans, **weights, use_cuda=False), retry_reason


def rank_v55(
    source: Path,
    media: MediaInfo,
    candidates: list[PointCandidate],
    weights: Path,
    data_dir: Path,
) -> SceneRanking:
    """Apply the frozen V5.5 release to measured windows from a Studio job."""
    if not media.has_audio or media.duration < 5:
        raise SceneInputUnavailable("V5.5 需要至少五秒且含音軌的原片。")
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != V55_SHA256:
        raise MediaError("V5.5 排序權重的 SHA-256 與 Studio 發行版本不符。")
    model = scene_v55_ranker.load(weights)
    batches = [_feature_spans(candidate, media.duration) for candidate in candidates]
    spans = [span for batch in batches for span in batch]
    measured, retry_reason = _measure_v55(source, media, spans, data_dir)
    matrix = np.asarray(
        [[window[name] for name in model.feature_names] for window in measured.features],
        dtype=np.float32,
    )
    rows = scene_v55_ranker.predict(
        model, matrix, model.feature_names, measured.core, measured.legacy, measured.route
    )
    decisions = scene_ranker.SceneDecisions(
        probabilities=np.asarray(
            [[r["scene_probabilities"][name] for name in scene_ranker.CLASSES] for r in rows]
        ),
        admitted=np.asarray([r["admitted"] for r in rows]),
        scene=np.asarray([scene_ranker.CLASSES.index(r["scene"]) for r in rows]),
        quality=np.asarray([r["score"] for r in rows]),
        # V5.5 can override the backbone cadence veto. Record that earlier
        # decision per window without declaring it the final rejection cause.
        cadence_filtered=np.zeros(len(rows), dtype=bool),
    )
    details = {
        "weights_sha256": digest,
        "input_schema": model.input_schema,
        "variant": model.variant,
        "feature_count": len(model.feature_names),
        "calibration": measured.calibration,
        "windows": [
            {"start_sec": float(start), "end_sec": float(end), **row}
            for (start, end), row in zip(spans, rows, strict=True)
        ],
    }
    if retry_reason:
        details["cpu_retry_reason"] = retry_reason
    return SceneRanking(
        _ranked(candidates, batches, decisions),
        model.version,
        measured.route,
        measured.table,
        details,
    )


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
    return rank(source, media, candidates, model, table_corners=table_corners).candidates


def rank(
    source: Path,
    media: MediaInfo,
    candidates: list[PointCandidate],
    model: dict,
    *,
    table_corners: np.ndarray | None = None,
) -> SceneRanking:
    version = model.get("model_version", scene_ranker.MODEL_VERSION)
    if not candidates:
        return SceneRanking([], version, "no_candidates", None)
    if not media.has_audio or media.duration < 5:
        raise MediaError("V5 requires a recording with an audio track and at least five seconds")
    known = _bound_calibration(source, model)
    table = table_corners if table_corners is not None else (known[0] if known else None)
    assessment = None
    if "fallback" in model:
        assessment = (
            scene_vision.assess_table(source, media.duration)
            if table is None
            else scene_vision.assess_corners(table, 1.0, "source-bound" if known else "provided")
        )
        table = assessment.corners
    elif table is None:
        table = scene_vision.infer_table(source, media.duration)
    batches = [_feature_spans(c, media.duration) for c in candidates]
    spans = [span for batch in batches for span in batch]
    envelope = scene_audio.band_envelope(source)
    center, scale = known[1] if known else scene_audio.session_standardize([envelope])[0]
    acoustic = scene_audio.normalize(envelope, center, scale)
    fallback = assessment is not None and not assessment.use_geometry
    try:
        decisions = _scene_decisions(source, media, spans, acoustic, table, model, fallback)
    except RuntimeError as error:
        raise MediaError(f"Player pose or scene processing failed: {error}") from error
    route = "global-unrectified" if fallback else "table-rectified"
    return SceneRanking(_ranked(candidates, batches, decisions), version, route, assessment)


def _scene_decisions(source, media, spans, acoustic, table, model, fallback):
    extra = {}
    detector = None
    if "cadence" in model:
        detector = scene_pose.PoseDetector(model["pose_weights"])
        peaks = scene_cadence.impact_peaks(source, media)
        cadence, regularity = zip(
            *(scene_cadence.window(peaks, start, end, media.duration) for start, end in spans),
            strict=True,
        )
        extra.update(cadence=np.stack(cadence), regularity=np.asarray(regularity))
    if fallback:
        trace = scene_global.track(source, media, spans, detector)
        scale, angles, travel = scene_global.prepare(trace)
        features = np.stack(
            [
                scene_global.window(
                    acoustic,
                    trace,
                    scale,
                    start,
                    end,
                    media.duration,
                    angles,
                    travel,
                    schema=model["fallback"].get("schema", scene_global.VERSION),
                )
                for start, end in spans
            ]
        )
        return scene_ranker.predict_global(model["fallback"], features, **extra)

    if detector is not None:
        poses = detector.track(source, media, table, spans)
        extra["pose"] = np.stack([scene_pose.window(poses, start, end) for start, end in spans])
    flow = scene_vision.track(
        source, media.rotation, table, cuda=bool(detector and detector.device == "cuda")
    )
    flow_scale = scene_features.motion_scale(flow)
    features = np.stack(
        [
            scene_features.extract(acoustic, flow, flow_scale, start, end, media.duration)[0]
            for start, end in spans
        ]
    )
    return scene_ranker.predict(model, features, **extra)


def _ranked(candidates, batches, decisions):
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
