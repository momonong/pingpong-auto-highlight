"""Portable NumPy inference for the V4 scene gate and match-only ranker."""

from pathlib import Path

import numpy as np

from research.tt_scene_v4 import features
from research.tt_v3_student.model import forward, normalize

MODEL_VERSION = "v4-ranker-1"
CLASSES = ("match_play", "drill", "idle")
PENALTY = 0.0


def point_structure(row: dict) -> list[float]:
    clip, around = row["rhythm"], row["context_rhythm"]
    here, nearby = clip["density"], around["density"]
    pause = row["pre_serve_pause_proxy"] or {}
    return [
        here,
        nearby,
        here - nearby,
        (here - nearby) / max(nearby, 0.25),
        clip["gap_variance_sec2"] or 0,
        around["gap_variance_sec2"] or 0,
        clip["longest_streak"] / max(clip["peak_count"], 1),
        around["longest_streak"] / max(around["peak_count"], 1),
        pause.get("quiet_gap_seconds", 0),
        pause.get("quiet_motion_fraction", 0),
        row["context_quiet_fraction"],
    ]


def scene_inputs(values: list[dict], prior_vectors: np.ndarray, variant: str) -> np.ndarray:
    if variant in {"point_structure", "point_structure_and_flow"}:
        x = np.array([point_structure(row) for row in values], dtype=np.float32)
    else:
        x = np.stack([features.vector(row) for row in values])
    if variant in {"scene_signals", "point_structure"}:
        return x
    if variant not in {"scene_and_flow", "point_structure_and_flow"}:
        raise ValueError("Unknown V4 scene feature set")
    flow = prior_vectors[:, :64].reshape(-1, 8, 8)
    energy = np.maximum(0.0, flow[:, :, [1, 5]])
    directions = np.abs(flow[:, :, [2, 3, 6, 7]])
    mean = energy.mean(axis=1)
    change = np.abs(np.diff(energy, axis=1)).mean(axis=1) / np.maximum(mean, 0.005)
    imbalance = np.abs(energy[..., 0] - energy[..., 1]) / np.maximum(energy.sum(axis=2), 0.01)
    return np.column_stack(
        (
            x,
            mean,
            change,
            imbalance.mean(axis=1),
            directions.mean(axis=1),
        )
    ).astype(np.float32)


def scene_probabilities(weights: dict, x: np.ndarray) -> np.ndarray:
    values = normalize(x, weights["center"], weights["scale"])
    if "hidden_weight" in weights:
        values = np.maximum(0.0, values @ weights["hidden_weight"].T + weights["hidden_bias"])
    logits = values @ weights["output_weight"].T + weights["output_bias"]
    probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return probabilities / probabilities.sum(axis=-1, keepdims=True)


def match_mask(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    return (probabilities.argmax(axis=-1) == 0) & (probabilities[..., 0] >= threshold)


def scene_evidence(values: list[dict], guards: dict) -> np.ndarray:
    codes = np.zeros(len(values), dtype=np.int8)
    if not guards:
        return codes
    for i, row in enumerate(values):
        inner, outer = row["rhythm"], row["context_rhythm"]
        nearby_variance = outer["gap_variance_sec2"]
        if (
            inner["valid_intervals"] >= 5
            and outer["valid_intervals"] >= 8
            and nearby_variance is not None
            and max(inner["gap_variance_sec2"], nearby_variance) < guards["periodic_variance"]
        ):
            codes[i] = 1
        elif (
            inner["density"] <= guards["low_density"]
            and inner["density"] - outer["density"] < guards["minimum_contrast"]
        ):
            codes[i] = 2
    return codes


def gated_scenes(probabilities: np.ndarray, threshold: float, evidence: np.ndarray):
    predicted = probabilities.argmax(axis=1)
    applied = np.where(predicted == 0, evidence, 0)
    classification = np.where(applied, applied, predicted)
    return classification, match_mask(probabilities, threshold) & (applied == 0), applied


def quality_features(values: list[dict]) -> np.ndarray:
    return np.stack([features.vector(row)[[0, 1, 2, 3, 10, 13]] for row in values])


def match_quality(ranker: dict, quality_x: np.ndarray, prior_x: np.ndarray) -> np.ndarray:
    old = forward(ranker["base"], prior_x)
    raw = normalize(old, ranker["score_center"], ranker["score_scale"])
    x = normalize(quality_x, ranker["center"], ranker["scale"])
    adjustment = 0.55 * np.tanh(x @ ranker["weight"] + ranker["bias"])
    return np.clip(ranker["intercept"] + ranker["slope"] * raw + adjustment, 1.0, 10.0)


def predict(model: dict, values: list[dict], prior_x: np.ndarray) -> dict:
    x = scene_inputs(values, prior_x, model["variant"])
    probabilities = scene_probabilities(model["scene"], x)
    policy = scene_evidence(values, model.get("scene_guards", {}))
    classification, admit, applied = gated_scenes(probabilities, model["threshold"], policy)
    scores = np.full(len(x), PENALTY, dtype=np.float32)
    if admit.any():
        quality = quality_features([r for r, take in zip(values, admit, strict=True) if take])
        scores[admit] = match_quality(model["ranker"], quality, prior_x[admit])
    return {
        "probabilities": probabilities,
        "classification": classification,
        "admitted": admit,
        "scores": scores,
        "scene_guard": applied,
    }


def save(path: Path, model: dict) -> None:
    scene, rank = model["scene"], model["ranker"]
    fields = {
        "model_version": MODEL_VERSION,
        "feature_version": features.VERSION,
        "variant": model["variant"],
        "threshold": model["threshold"],
        "classes": np.asarray(CLASSES),
        "penalty": PENALTY,
    }
    fields.update({f"scene__{k}": value for k, value in scene.items()})
    fields.update({f"guard__{k}": value for k, value in model.get("scene_guards", {}).items()})
    fields.update({f"rank__{k}": value for k, value in rank.items() if k != "base"})
    fields.update({f"prior__{k}": value for k, value in rank["base"].items()})
    features.save_arrays(path, **fields)


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as value:
        weights = dict(value)
    if (
        weights["model_version"].item() != MODEL_VERSION
        or weights["feature_version"].item() != features.VERSION
        or tuple(weights["classes"].tolist()) != CLASSES
        or float(weights["penalty"]) != PENALTY
    ):
        raise ValueError("Ranker weights do not match the V4 cascade")

    def section(prefix):
        return {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}

    return {
        "variant": weights["variant"].item(),
        "threshold": float(weights["threshold"]),
        "scene": section("scene__"),
        "scene_guards": {k: float(v) for k, v in section("guard__").items()},
        "ranker": dict(section("rank__"), base=section("prior__")),
    }
