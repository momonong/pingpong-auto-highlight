"""NumPy inference for the V5.5 semantic residual scene and point ranker."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from pingpong_highlight.pipeline import (
    scene_cadence,
    scene_features,
    scene_global,
    scene_pose,
    scene_ranker,
)

MODEL_VERSION = "v5.5-semantic-residual-scene-ranker-1"
INPUT_SCHEMA = "tt-v55-window-semantics-1"
GLOBAL_ROUTE = "global-unrectified"
RECTIFIED_ROUTE = "table-rectified"
CLASSES = scene_ranker.CLASSES
SEMANTIC_CONCEPTS = (
    "short_bilateral_exchange",
    "post_exchange_reset",
    "repeated_fixed_feeding",
    "off_table_dominant",
    "partial_visibility",
)
_RESCUE_CUES = (
    "pixel_bilateral_halfsecond_peak",
    "pixel_outside_vs_main",
    "pixel_opposite_side_peak_rate",
)
_SIDE_FRACTION = 0.25
_FEATURE_COUNT = 113
_TEMPORAL_WIDTH = 26


@dataclass(frozen=True)
class _Policy:
    variant: str
    keep: float
    rescue: float
    drill_veto: float
    rank_weight: float
    rank_penalty: float
    high_quality_minimum: float
    active_drill_ceiling: float
    main_peak_floor: float
    background_ceiling: float
    alternating_rate_floor: float


@dataclass(frozen=True)
class SceneV55Model:
    version: str
    input_schema: str
    feature_names: tuple[str, ...]
    _backbone: dict[str, Any]
    _side: dict[str, np.ndarray]
    _residual: dict[str, np.ndarray]
    _policy: _Policy
    _temporal_columns: tuple[int, ...]
    _rescue_columns: tuple[int, ...]

    @property
    def variant(self) -> str:
        return self._policy.variant


def _section(arrays, prefix: str) -> dict[str, np.ndarray]:
    return {key.removeprefix(prefix): arrays[key] for key in arrays if key.startswith(prefix)}


def _linear_shapes(arrays, name: str, inputs: int, outputs: int, *, bias: bool = True):
    if (
        min(inputs, outputs) <= 0
        or arrays[f"{name}_weight"].shape != (outputs, inputs)
        or (bias and arrays[f"{name}_bias"].shape != (outputs,))
    ):
        raise ValueError(f"Invalid V5.5 layer dimensions for {name}")


def _load_backbone(base: dict[str, np.ndarray]) -> dict[str, Any]:
    if (
        base["model_version"].item() != scene_ranker.MODEL_VERSION
        or base["feature_version"].item() != scene_features.VERSION
        or tuple(base["feature_names"].tolist()) != scene_features.FEATURES
        or tuple(base["classes"].tolist()) != CLASSES
        or base["pose_version"].item() != scene_pose.VERSION
        or base["cadence_version"].item() != scene_cadence.VERSION
        or base["fallback_feature_version"].item() != scene_global.STANCE_VERSION
        or tuple(base["fallback_feature_names"].tolist()) != scene_global.STANCE_FEATURES
        or base["global_cadence_policy"].item() != scene_ranker.PRACTICE_POLICY
    ):
        raise ValueError("V5.5 backbone uses a different camera feature schema or policy")

    projective_width = len(scene_features.FEATURES)
    global_width = len(scene_global.STANCE_FEATURES)
    cadence_width = scene_cadence.DIMENSION
    projective_controls = ("threshold", "margin", "cadence_cutoff")
    fallback_controls = (*projective_controls, "practice_threshold")
    projective = {name: float(base[name].item()) for name in projective_controls}
    fallback = {name: float(base[f"global_{name}"].item()) for name in fallback_controls}
    minimum_quality = float(base["global_minimum_point_quality"].item())
    if not all(0 <= x <= 1 for x in (*projective.values(), *fallback.values())) or (
        not 0 <= minimum_quality <= 10
    ):
        raise ValueError("Invalid V5.5 backbone policy thresholds")
    return {
        **projective,
        "scene": scene_ranker._head(
            base, "scene__", projective_width + scene_pose.DIMENSION, len(CLASSES)
        ),
        "rank": scene_ranker._head(base, "rank__", projective_width, 1),
        "cadence": scene_ranker._head(base, "cadence__", cadence_width, len(CLASSES)),
        "fallback": {
            **fallback,
            "minimum_point_quality": minimum_quality,
            "cadence_policy": scene_ranker.PRACTICE_POLICY,
            "scene": scene_ranker._head(base, "global_scene__", global_width, len(CLASSES)),
            "rank": scene_ranker._head(base, "global_rank__", global_width, 1),
            "practice": scene_ranker._head(
                base, "global_practice__", global_width + cadence_width, 2
            ),
        },
    }


def _load_head(arrays, prefix: str) -> SceneV55Model:
    """Load one head from an open, pickle-disabled NPZ."""
    version = arrays["model_version"].item()
    input_schema = arrays["input_schema"].item()
    feature_names = arrays["feature_names"]
    if feature_names.shape != (_FEATURE_COUNT,) or feature_names.dtype.kind != "U":
        raise ValueError("Invalid V5.5 feature names")
    names = tuple(feature_names.tolist())
    temporal_columns = tuple(i for i, name in enumerate(names) if name.startswith("v53_"))
    if (
        version != MODEL_VERSION
        or input_schema != INPUT_SCHEMA
        or tuple(arrays["classes"].tolist()) != CLASSES
        or len(set(names)) != len(names)
        or len(temporal_columns) != _TEMPORAL_WIDTH
        or not all(name in names for name in _RESCUE_CUES)
    ):
        raise ValueError("Not a V5.5 scene ranker with the expected feature schema")

    head = _section(arrays, prefix)
    base = _section(head, "base/")
    side = _section(base, "side__")
    residual = _section(head, "residual/")
    if not all(
        x.dtype.kind == "f" and np.isfinite(x).all()
        for x in (*side.values(), *(v for k, v in residual.items() if k != "columns"))
    ):
        raise ValueError("Invalid V5.5 temporal or residual weights")
    if (
        side["center"].shape != (_TEMPORAL_WIDTH,)
        or side["spread"].shape != (_TEMPORAL_WIDTH,)
        or (side["spread"] <= 0).any()
    ):
        raise ValueError("Invalid V5.5 temporal normalizer")
    side_hidden_width = side["rank_0_bias"].size
    _linear_shapes(side, "rank_0", _TEMPORAL_WIDTH, side_hidden_width)
    _linear_shapes(side, "rank_2", side_hidden_width, 1)

    columns = residual["columns"]
    width = columns.size
    if (
        columns.ndim != 1
        or columns.dtype.kind not in "iu"
        or len(np.unique(columns)) != width
        or not width
        or (columns < 0).any()
        or (columns >= len(names)).any()
        or residual["center"].shape != (width,)
        or residual["scale"].shape != (width,)
        or (residual["scale"] < 0).any()
    ):
        raise ValueError("Invalid V5.5 residual feature selection or normalizer")
    hidden_width = residual["residual_encode_bias"].size
    concepts_width = len(SEMANTIC_CONCEPTS)
    _linear_shapes(residual, "residual_encode", width, hidden_width)
    _linear_shapes(residual, "residual_auxiliary", hidden_width, concepts_width)
    _linear_shapes(residual, "residual_scene", hidden_width + concepts_width, 2)
    _linear_shapes(residual, "residual_skip", width, 2, bias=False)
    _linear_shapes(residual, "residual_rank", hidden_width, 1)

    policy_values = {field.name: head[f"policy/{field.name}"].item() for field in fields(_Policy)}
    policy = _Policy(**policy_values)
    if not isinstance(policy.variant, str) or not all(
        np.isfinite(x) for k, x in policy_values.items() if k != "variant"
    ):
        raise ValueError("Invalid V5.5 residual policy")
    return SceneV55Model(
        version,
        input_schema,
        names,
        _load_backbone(base),
        side,
        residual,
        policy,
        temporal_columns,
        tuple(names.index(name) for name in _RESCUE_CUES),
    )


def load(path: Path | str) -> SceneV55Model:
    """Load the full-data fit used for new footage."""
    with np.load(path, allow_pickle=False) as arrays:
        try:
            return _load_head(arrays, "final/")
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Incomplete or malformed V5.5 checkpoint at {path}") from exc


def _legacy_vector(item, name: str, width: int) -> np.ndarray:
    values = np.asarray(item.get(name), dtype=np.float32)
    if values.shape != (width,) or not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid V5.5 backbone features for {name}")
    return values


def _backbone_outputs(backbone, legacy_inputs, routes):
    rank_values = {"global": [], "projective": []}
    rank_indices = {"global": [], "projective": []}
    inherited, cadence_filtered = [], []
    for i, (item, route) in enumerate(zip(legacy_inputs, routes, strict=True)):
        if (
            route not in (GLOBAL_ROUTE, RECTIFIED_ROUTE)
            or ("global" in item) != (route == GLOBAL_ROUTE)
            or ("projective" in item) != (route == RECTIFIED_ROUTE)
        ):
            raise ValueError("V5.5 source route differs from the backbone inputs")
        cadence = _legacy_vector(item, "cadence", scene_cadence.DIMENSION)[None, :]
        regularity = np.asarray([item.get("regularity")], dtype=np.float64)
        if regularity.shape != (1,) or np.isnan(regularity).any():
            raise ValueError("Invalid V5.5 backbone cadence regularity")
        if route == GLOBAL_ROUTE:
            width = len(scene_global.STANCE_FEATURES)
            values = _legacy_vector(item, "global", width)
            gate = scene_ranker.predict_global(
                backbone["fallback"], values[None, :], cadence, regularity
            )
            key = "global"
        else:
            values = _legacy_vector(item, "projective", len(scene_features.FEATURES))
            pose = _legacy_vector(item, "pose", scene_pose.DIMENSION)[None, :]
            gate = scene_ranker.predict(
                backbone, values[None, :], pose=pose, cadence=cadence, regularity=regularity
            )
            key = "projective"
        rank_values[key].append(values)
        rank_indices[key].append(i)
        inherited.append(gate.admitted[0])
        cadence_filtered.append(gate.cadence_filtered[0])

    quality = np.zeros(len(routes), dtype=np.float64)
    for key, head in (("global", backbone["fallback"]["rank"]), ("projective", backbone["rank"])):
        if rank_indices[key]:
            quality[rank_indices[key]] = scene_ranker.point_quality(
                head, np.stack(rank_values[key])
            )
    return np.asarray(inherited, dtype=bool), cadence_filtered, quality


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values.astype(np.float64)))


def _side_quality(side, temporal):
    values = scene_ranker.scale_inputs(temporal, side["center"], side["spread"], limit=4).astype(
        np.float32
    )
    hidden = np.tanh(values @ side["rank_0_weight"].T + side["rank_0_bias"])
    raw = (hidden @ side["rank_2_weight"].T + side["rank_2_bias"]).ravel().astype(np.float64)
    return 1 + 9 / (1 + np.exp(-raw))


def _residual_outputs(bundle, matrix):
    scale = bundle["scale"]
    z = (matrix[:, bundle["columns"]] - bundle["center"]) / np.where(scale > 0, scale, 1)
    values = np.where(scale > 0, np.clip(z, -5, 5), 0).astype(np.float32)

    def linear(inputs, name, *, bias=True):
        y = inputs @ bundle[f"residual_{name}_weight"].T
        return y + bundle[f"residual_{name}_bias"] if bias else y

    hidden = np.tanh(linear(values, "encode"))
    concepts = linear(hidden, "auxiliary")
    logits = linear(np.column_stack((hidden, np.tanh(concepts))), "scene") + linear(
        values, "skip", bias=False
    )
    active, matched = _sigmoid(logits).T
    probability = np.column_stack((active * matched, active * (1 - matched), 1 - active))
    return probability, np.tanh(linear(hidden, "rank")[:, 0]).astype(np.float64), _sigmoid(concepts)


def predict(
    model: SceneV55Model,
    features_matrix: np.ndarray,
    feature_names: Sequence[str],
    temporal_core: np.ndarray | None,
    legacy_inputs: Sequence[Mapping[str, np.ndarray | float]],
    route: str | Sequence[str],
) -> list[dict[str, Any]]:
    """Return aligned, JSON-ready predictions from measured features and camera routes."""
    n_rows = len(legacy_inputs)
    routes = [route] * n_rows if isinstance(route, str) else list(route)
    matrix = np.asarray(features_matrix, dtype=np.float32)
    if (
        tuple(feature_names) != model.feature_names
        or matrix.shape != (n_rows, len(model.feature_names))
        or len(routes) != n_rows
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Feature evidence does not match the V5.5 input schema")
    temporal = np.ascontiguousarray(matrix[:, model._temporal_columns])
    if temporal_core is not None and not np.array_equal(
        temporal, np.asarray(temporal_core, dtype=np.float32)
    ):
        raise ValueError("V5.5 temporal core does not match the named feature columns")
    if not n_rows:
        return []

    inherited, filtered, raw_quality = _backbone_outputs(model._backbone, legacy_inputs, routes)
    backbone_quality = (1 - _SIDE_FRACTION) * raw_quality + _SIDE_FRACTION * _side_quality(
        model._side, temporal
    )
    probability, semantic_rank, concepts = _residual_outputs(model._residual, matrix)
    policy = model._policy
    cutoff = np.where(inherited, policy.keep, policy.rescue)
    ordinary = (probability[:, 0] >= cutoff) & (probability[:, 1] < policy.drill_veto)
    rescued = np.zeros(n_rows, dtype=bool)
    if policy.high_quality_minimum <= 10:
        main_peak, background, alternating = matrix[:, model._rescue_columns].T
        drill_given_active = probability[:, 1] / np.maximum(probability[:, :2].sum(axis=1), 1e-10)
        rescued = (
            ~ordinary
            & (backbone_quality >= policy.high_quality_minimum)
            & (drill_given_active <= policy.active_drill_ceiling)
            & (main_peak >= policy.main_peak_floor)
            & (background <= policy.background_ceiling)
            & (alternating >= policy.alternating_rate_floor)
        )
    admitted = ordinary | rescued
    quality = np.clip(
        backbone_quality
        + policy.rank_weight * semantic_rank
        - policy.rank_penalty * (1 - probability[:, 0]),
        0.01,
        10.0,
    )
    scores = np.where(admitted, quality, 0.0)
    scenes = np.where(admitted, 0, 1 + np.argmax(probability[:, 1:], axis=1))
    return [
        {
            "admitted": bool(admitted[i]),
            "scene": CLASSES[scene],
            "route": routes[i],
            "scene_confidence": float(probability[i, scene]),
            "high_quality_rescue": bool(rescued[i]),
            "score": float(scores[i]),
            "ungated_quality": float(quality[i]),
            "backbone_quality": float(backbone_quality[i]),
            "backbone_admitted": bool(inherited[i]),
            "backbone_cadence_filtered": bool(filtered[i]),
            "semantic_rank_signal": float(semantic_rank[i]),
            "scene_probabilities": dict(zip(CLASSES, map(float, probability[i]), strict=True)),
            "predicted_semantic_concepts": dict(
                zip(SEMANTIC_CONCEPTS, map(float, concepts[i]), strict=True)
            ),
        }
        for i, scene in enumerate(scenes)
    ]
