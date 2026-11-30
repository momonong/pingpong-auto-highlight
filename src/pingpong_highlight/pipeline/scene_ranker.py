"""Portable two-stage V5 classifier and match-only margin ranker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pingpong_highlight.pipeline import scene_cadence, scene_features, scene_pose

MODEL_VERSION = "v5-robust-cascade-2"
CLASSES = ("match_play", "warm_up_drill", "idle")


def scale_inputs(
    x: np.ndarray, center: np.ndarray, spread: np.ndarray, *, limit: float = 5
) -> np.ndarray:
    return np.clip((x - center) / spread, -limit, limit)


def mlp(pack: dict[str, Any], x: np.ndarray, *, limit: float = 5) -> np.ndarray:
    out = scale_inputs(x, pack["center"], pack["scale"], limit=limit)
    weights = sorted(int(k[1:]) for k in pack if k.startswith("W"))
    for i in weights:
        out = out @ pack[f"W{i}"].T + pack[f"b{i}"]
        if i != weights[-1]:
            out = np.maximum(out, 0)
    return out


def probabilities(head: dict[str, Any], x: np.ndarray) -> np.ndarray:
    logits = mlp(head, x)
    scaled = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return scaled / scaled.sum(axis=1, keepdims=True)


def match_policy(scores: np.ndarray, threshold: float, margin: float) -> np.ndarray:
    return (scores[:, 0] >= threshold) & (scores[:, 0] - np.max(scores[:, 1:], axis=1) >= margin)


def cadence_veto(
    head: dict, values: np.ndarray, regularity: np.ndarray, cutoff: float
) -> np.ndarray:
    predicted = mlp(head, values, limit=6).argmax(axis=1)
    return (predicted == 1) | (regularity < cutoff)


@dataclass(frozen=True)
class SceneDecisions:
    probabilities: np.ndarray
    admitted: np.ndarray
    scene: np.ndarray
    quality: np.ndarray
    cadence_filtered: np.ndarray


def predict(
    model: dict[str, Any],
    values: np.ndarray,
    *,
    pose: np.ndarray | None = None,
    cadence: np.ndarray | None = None,
    regularity: np.ndarray | None = None,
) -> SceneDecisions:
    if (
        values.ndim != 2
        or values.shape[1] != len(scene_features.FEATURES)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid V5 feature batch")
    if not len(values):
        return SceneDecisions(
            np.empty((0, 3)),
            np.empty(0, bool),
            np.empty(0, int),
            np.empty(0, float),
            np.empty(0, bool),
        )
    filtered = np.zeros(len(values), dtype=bool)
    scene_values = values
    if "cadence" in model:
        if (
            pose is None
            or pose.shape != (len(values), scene_pose.DIMENSION)
            or not np.isfinite(pose).all()
            or cadence is None
            or cadence.shape != (len(values), scene_cadence.DIMENSION)
            or not np.isfinite(cadence).all()
            or regularity is None
            or regularity.shape != (len(values),)
            or np.isnan(regularity).any()
        ):
            raise ValueError("Missing or invalid V5 pose and cadence features")
        scene_values = np.column_stack((values, pose))
        filtered = cadence_veto(model["cadence"], cadence, regularity, model["cadence_cutoff"])
    scene = probabilities(model["scene"], scene_values)
    admit = match_policy(scene, model["threshold"], model["margin"]) & ~filtered
    strength = np.zeros(len(values), dtype=np.float32)
    if admit.any():
        raw = mlp(model["rank"], values[admit])[:, 0]
        strength[admit] = 10 / (1 + np.exp(-np.clip(raw, -24, 24)))
    classes = np.where(filtered, 1, np.argmax(scene, axis=1))
    return SceneDecisions(scene, admit, classes, strength, filtered)


def artifact_fields(model: dict[str, Any]) -> dict[str, Any]:
    heads = [name for name in ("scene", "rank", "cadence") if name in model]
    fields = {key: value for (key, value) in model.items() if key not in heads}
    fields.update(
        model_version=MODEL_VERSION,
        feature_version=scene_features.VERSION,
        feature_names=np.asarray(scene_features.FEATURES),
        classes=np.asarray(CLASSES),
    )
    if "cadence" in model:
        fields.update(pose_version=scene_pose.VERSION, cadence_version=scene_cadence.VERSION)
    for name in heads:
        fields.update({f"{name}__{k}": value for k, value in model[name].items()})
    return fields


def _head(
    arrays: dict[str, np.ndarray], prefix: str, dimension: int, outputs: int
) -> dict[str, np.ndarray]:
    result = {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}
    center, scale = result.get("center"), result.get("scale")
    if (
        center is None
        or scale is None
        or center.shape != (dimension,)
        or scale.shape != (dimension,)
    ):
        raise ValueError("V5 input normalizer dimensions are invalid")
    if not all(np.isfinite(x).all() for x in result.values()) or (scale <= 0).any():
        raise ValueError("Invalid V5 normalization or weights")
    layers = [k for k in result if k.startswith("W")]
    if not layers or len(layers) > 3:
        raise ValueError("Invalid V5 head depth")
    for i in range(len(layers)):
        weight, bias = result.get(f"W{i}"), result.get(f"b{i}")
        if (
            weight is None
            or bias is None
            or weight.ndim != 2
            or weight.shape != (len(bias), dimension)
        ):
            raise ValueError("V5 head shape differs from the artifact contract")
        dimension = len(bias)
    if dimension != outputs:
        raise ValueError("V5 head output count is invalid")
    return result


def load(path: Path, *, require_acceptance: bool = True) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if (
        arrays["model_version"].item() != MODEL_VERSION
        or arrays["feature_version"].item() != scene_features.VERSION
        or tuple(arrays["feature_names"].tolist()) != scene_features.FEATURES
        or tuple(arrays["classes"].tolist()) != CLASSES
    ):
        raise ValueError("V5 checkpoint uses a different feature schema")
    accepted = arrays["loso_accepted"].item()
    if type(accepted) is not bool:
        raise ValueError("Expected a boolean V5 acceptance marker")
    if accepted and (
        int(arrays["loso_folds"].item()) != 5
        or not 0.75 <= float(arrays["loso_match_recall"].item()) <= 1.0
        or not 0.0 <= float(arrays["loso_drill_rate"].item()) <= 0.20
        or int(arrays.get("loso_rescued_matches", 0)) < 5
        or int(arrays.get("loso_excluded_original_drills", 0)) != 4
    ):
        raise ValueError("V5 checkpoint does not carry the five-session acceptance result")
    if require_acceptance and not accepted:
        raise ValueError("V5 model is an unaccepted experimental checkpoint")
    has_cadence = "pose_version" in arrays
    if (accepted or has_cadence) and (
        not has_cadence
        or arrays["pose_version"].item() != scene_pose.VERSION
        or arrays["cadence_version"].item() != scene_cadence.VERSION
    ):
        raise ValueError("V5 checkpoint uses a different pose or cadence schema")
    threshold = float(arrays["threshold"].item())
    margin = float(arrays["margin"].item())
    if not 0 <= threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError("V5 decision policy is invalid")
    calibration = {}
    if "geometry_sha" in arrays:
        stats = arrays.get("source_audio_stats")
        if stats is None or stats.shape != (len(arrays["geometry_sha"]), 2):
            raise ValueError("V5 calibrated audio statistics are missing")
        for sha, size, corners, audio in zip(
            arrays["geometry_sha"],
            arrays["geometry_size"],
            arrays["geometry_points"],
            stats,
            strict=True,
        ):
            valid = corners.shape == (4, 2) and np.isfinite(corners).all()
            if (
                len(sha) != 64
                or int(size) <= 0
                or not valid
                or str(sha) in calibration
                or not np.isfinite(audio).all()
                or audio[1] <= 0
            ):
                raise ValueError("V5 calibrated original identity is invalid")
            calibration[str(sha)] = (int(size), corners, tuple(map(float, audio)))
    dimension = len(scene_features.FEATURES)
    result = {
        "scene": _head(
            arrays, "scene__", dimension + scene_pose.DIMENSION if has_cadence else dimension, 3
        ),
        "rank": _head(arrays, "rank__", dimension, 1),
        "threshold": threshold,
        "margin": margin,
        "loso_accepted": accepted,
        "calibration": calibration,
    }
    if has_cadence:
        cutoff = float(arrays["cadence_cutoff"].item())
        if not 0 <= cutoff <= 1:
            raise ValueError("V5 cadence regularity cutoff is invalid")
        result.update(
            cadence=_head(arrays, "cadence__", scene_cadence.DIMENSION, 3),
            cadence_cutoff=cutoff,
            pose_weights=path.with_name(scene_pose.FILENAME),
        )
    return result
