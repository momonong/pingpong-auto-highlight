"""Portable two-stage V5 classifier and match-only margin ranker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pingpong_highlight.pipeline import scene_cadence, scene_features, scene_global, scene_pose

MODEL_VERSION = "v5-robust-cascade-2"
FALLBACK_MODEL_VERSION = "v5.1-camera-adaptive-cascade-1"
CLASSES = ("match_play", "warm_up_drill", "idle")
FALLBACK_CADENCE_POLICIES = {
    "legacy-veto": (0.0, 0.0),
    "soft-drill-veto": (0.25, 0.64),
    "cadence-blend": (0.40, 0.70),
}
PRACTICE_POLICY = "match-vs-practice"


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


def probabilities(head: dict[str, Any], x: np.ndarray, *, limit: float = 5) -> np.ndarray:
    logits = mlp(head, x, limit=limit)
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
    return _predict_heads(model, scene_values, values, filtered)


def _predict_heads(model, scene_values, rank_values, filtered):
    scene = probabilities(model["scene"], scene_values)
    return _scene_decisions(model, scene, rank_values, filtered)


def _scene_decisions(model, scene, rank_values, filtered):
    admit = match_policy(scene, model["threshold"], model["margin"]) & ~filtered
    strength = np.zeros(len(rank_values), dtype=np.float32)
    if admit.any():
        strength[admit] = point_quality(model["rank"], rank_values[admit])
        admit &= strength >= model.get("minimum_point_quality", 0)
        strength[~admit] = 0
    classes = np.where(filtered, 1, np.argmax(scene, axis=1))
    return SceneDecisions(scene, admit, classes, strength, filtered)


def point_quality(head, rank_values):
    raw = mlp(head, rank_values)[:, 0]
    return 10 / (1 + np.exp(-np.clip(raw, -24, 24)))


def fallback_policy(visual, cadence, regularity, cutoff, policy):
    mix, drill_probability = FALLBACK_CADENCE_POLICIES[policy]
    if policy == "legacy-veto":
        filtered = (cadence.argmax(axis=1) == 1) | (regularity < cutoff)
    else:
        filtered = cadence[:, 1] >= drill_probability
    return (1 - mix) * visual + mix * cadence, filtered


def predict_global(model, features, cadence, regularity):
    columns = len(model["scene"]["center"])
    if (
        features.ndim != 2
        or features.shape[1] not in (columns, len(scene_global.FEATURES))
        or not len(features)
        or not np.isfinite(features).all()
        or cadence.shape != (len(features), scene_cadence.DIMENSION)
        or not np.isfinite(cadence).all()
        or regularity.shape != (len(features),)
        or np.isnan(regularity).any()
    ):
        raise ValueError("Missing or invalid V5.1 global features")
    features = features[:, :columns]
    scene = probabilities(model["scene"], features)
    if model["cadence_policy"] == PRACTICE_POLICY:
        active = np.column_stack((features, cadence))
        filtered = probabilities(model["practice"], active)[:, 1] >= model["practice_threshold"]
    else:
        scene, filtered = fallback_policy(
            scene,
            probabilities(model["cadence"], cadence, limit=6),
            regularity,
            model["cadence_cutoff"],
            model["cadence_policy"],
        )
    return _scene_decisions(model, scene, features, filtered)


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


def fallback_fields(model):
    names = tuple(name for name in ("scene", "rank", "cadence", "practice") if name in model)
    columns = len(model["scene"]["center"])
    version, features = next(
        (schema, names)
        for schema, names in scene_global.FEATURE_SCHEMAS.items()
        if len(names) == columns
    )
    return {
        "fallback_feature_version": version,
        "fallback_feature_names": np.asarray(features),
        **{f"global_{k}": value for k, value in model.items() if k not in names},
        **{f"global_{name}__{k}": value for name in names for k, value in model[name].items()},
    }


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


def _accepted_metrics(arrays, version):
    matches = float(arrays["loso_match_recall"].item())
    drills = float(arrays["loso_drill_rate"].item())
    if int(arrays["loso_folds"].item()) != 5:
        return False
    if version == FALLBACK_MODEL_VERSION:
        return (
            0.80 <= matches <= 1
            and 0 <= drills <= 0.10
            and int(arrays["loso_20261128_total"].item()) == 24
            and 17 <= int(arrays["loso_20261128_accepted"].item()) <= 24
        )
    return (
        0.75 <= matches <= 1
        and 0 <= drills <= 0.20
        and int(arrays.get("loso_rescued_matches", 0)) >= 5
        and int(arrays.get("loso_excluded_original_drills", 0)) == 4
    )


def load(path: Path, *, require_acceptance: bool = True) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    version = arrays["model_version"].item()
    if (
        version not in (MODEL_VERSION, FALLBACK_MODEL_VERSION)
        or arrays["feature_version"].item() != scene_features.VERSION
        or tuple(arrays["feature_names"].tolist()) != scene_features.FEATURES
        or tuple(arrays["classes"].tolist()) != CLASSES
    ):
        raise ValueError("V5 checkpoint uses a different feature schema")
    accepted = arrays["loso_accepted"].item()
    if type(accepted) is not bool:
        raise ValueError("Expected a boolean V5 acceptance marker")
    if accepted and not _accepted_metrics(arrays, version):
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
        "model_version": version,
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
    if version == FALLBACK_MODEL_VERSION:
        schema = arrays["fallback_feature_version"].item()
        features = scene_global.FEATURE_SCHEMAS.get(schema)
        if (
            not has_cadence
            or features is None
            or tuple(arrays["fallback_feature_names"].tolist()) != features
        ):
            raise ValueError("V5.1 checkpoint uses a different fallback feature schema")
        dimension = len(features)
        controls = {
            name: float(arrays[f"global_{name}"].item())
            for name in ("threshold", "margin", "cadence_cutoff")
        }
        if any(not 0 <= value <= 1 for value in controls.values()):
            raise ValueError("V5.1 fallback decision policy is invalid")
        cadence_policy = arrays["global_cadence_policy"].item()
        if cadence_policy not in (*FALLBACK_CADENCE_POLICIES, PRACTICE_POLICY):
            raise ValueError("Invalid fallback cadence policy")
        result["fallback"] = controls | {
            "schema": schema,
            "scene": _head(arrays, "global_scene__", dimension, 3),
            "rank": _head(arrays, "global_rank__", dimension, 1),
            "cadence": _head(arrays, "global_cadence__", scene_cadence.DIMENSION, 3),
            "cadence_policy": cadence_policy,
        }
        minimum_quality = float(arrays.get("global_minimum_point_quality", np.asarray(0)).item())
        if not 0 <= minimum_quality <= 10:
            raise ValueError("Invalid fallback point-quality floor")
        result["fallback"]["minimum_point_quality"] = minimum_quality
        if cadence_policy == PRACTICE_POLICY:
            cutoff = float(arrays["global_practice_threshold"].item())
            if not 0 <= cutoff <= 1:
                raise ValueError("Invalid practice-veto probability")
            result["fallback"].update(
                practice_threshold=cutoff,
                practice=_head(arrays, "global_practice__", dimension + scene_cadence.DIMENSION, 2),
            )
    return result
