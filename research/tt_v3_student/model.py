"""Shared held-out metrics and a portable, single-window MLP."""

import os
import tempfile
import time
from pathlib import Path

import numpy as np

from research.tt_v3_student.corpus import FEATURE_VERSION


def normalize(x: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip((x - center) / scale, -6, 6)


def scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q25, center, q75 = np.quantile(x, [0.25, 0.50, 0.75], axis=0)
    scale = np.maximum((q75 - q25) / 1.349, np.maximum(x.std(axis=0) / 3, 1e-4))
    return center.astype(np.float32), scale.astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def forward(model: dict, x: np.ndarray) -> np.ndarray:
    hidden = normalize(x, model["center"], model["scale"])
    for index in (0, 1, 2):
        hidden = hidden @ model[f"weight{index}"].T + model[f"bias{index}"]
        if index < 2:
            hidden = np.maximum(hidden, 0)
    return hidden[..., 0]


def weights(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        result = dict(data)
    if result["feature_version"].item() != FEATURE_VERSION:
        raise ValueError("Checkpoint feature schema differs from runtime")
    return result


def save_weights(path: Path, model: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        np.savez_compressed(f, feature_version=FEATURE_VERSION, **model)
        temp = Path(f.name)
    os.replace(temp, path)


def confusion(expected: np.ndarray, found: np.ndarray) -> dict:
    expected = np.asarray(expected, dtype=bool)
    found = np.asarray(found, dtype=bool)
    if expected.shape != found.shape or not len(expected):
        raise ValueError("Recall requires the same nonempty set of windows")
    tp = int(np.sum(expected & found))
    fn = int(np.sum(expected & ~found))
    tn = int(np.sum(~expected & ~found))
    fp = int(np.sum(~expected & found))
    return {
        "n": len(expected),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "recall": tp / (tp + fn) if tp + fn else None,
        "miss_rate": fn / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "keep_rate": (tp + fp) / len(expected),
    }


def measure(call, xs: np.ndarray, repetitions: int = 8) -> dict:
    for x in xs[:32]:
        call(x)
    samples = []
    for _ in range(repetitions):
        for x in xs:
            start = time.perf_counter_ns()
            call(x)
            samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "n": len(samples),
        "p50_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "max_ms": max(samples),
    }
