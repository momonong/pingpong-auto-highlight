"""Train V3-Rally with a frozen 469/198 session split."""

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research.tt_highlights_v1.common import digest, save
from research.tt_v3_student.corpus import load, save_jsonl, split_counts
from research.tt_v3_student.features import matrices
from research.tt_v3_student.model import (
    confusion,
    forward,
    measure,
    normalize,
    save_weights,
    scaler,
    sigmoid,
    weights,
)

SEED = 20261130
HIDDEN = (48, 16)
EPOCHS = 64
POS_WEIGHT = 2.25
CALIBRATION_TARGET = 0.95


def network(dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, HIDDEN[0]),
        nn.ReLU(),
        nn.Dropout(0.18),
        nn.Linear(HIDDEN[0], HIDDEN[1]),
        nn.ReLU(),
        nn.Linear(HIDDEN[1], 1),
    )


def matrix(rows: list[dict], inputs: dict) -> np.ndarray:
    return np.stack([inputs[row["chunk_id"]] for row in rows])


def targets(rows: list[dict]) -> np.ndarray:
    return np.asarray([row["is_rally"] for row in rows], dtype=bool)


def _fit(x: np.ndarray, y: np.ndarray, device: str, seed: int) -> dict:
    torch.manual_seed(seed)
    center, scale = scaler(x)
    xv = torch.as_tensor(normalize(x, center, scale), device=device)
    yv = torch.as_tensor(y, dtype=torch.float32, device=device)
    model = network(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT, device=device))
    shuffle = np.random.default_rng(seed)
    updates = 0
    for _ in range(EPOCHS):
        for positions in np.array_split(shuffle.permutation(len(x)), math.ceil(len(x) / 64)):
            indices = torch.from_numpy(positions).to(device)
            loss = loss_fn(model(xv[indices]).squeeze(1), yv[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            updates += 1
    model.eval()
    portable = {"center": center, "scale": scale}
    for i, layer in enumerate(x for x in model if isinstance(x, nn.Linear)):
        portable[f"weight{i}"] = layer.weight.detach().cpu().numpy()
        portable[f"bias{i}"] = layer.bias.detach().cpu().numpy()
    with torch.inference_mode():
        baseline = model(xv).squeeze(1).cpu().numpy()
    np.testing.assert_allclose(forward(portable, x), baseline, atol=2e-5, rtol=2e-5)
    portable["updates"] = updates
    return portable


def thresholds(groups: dict) -> float:
    """Choose the strongest common filter that retains 95% of each held-out training day."""
    maxima = []
    for probs, expected in groups.values():
        positives = np.sort(probs[expected])
        if not len(positives) or expected.all():
            raise ValueError("A calibration day has no positives or no negatives")
        allowed_misses = math.floor((1 - CALIBRATION_TARGET) * len(positives))
        maxima.append(positives[allowed_misses])
    return float(min(maxima))


def train(corpus: dict, work: Path, device: str) -> dict:
    start = time.perf_counter()
    xs, _ = matrices(corpus, work)
    train_rows, val = (corpus["split"][key] for key in ("train", "val"))
    by_day = defaultdict(list)
    for row in train_rows:
        by_day[row["session_id"]].append(row)
    if corpus["validation_session"] in by_day or len(by_day) < 2:
        raise ValueError("Model selection must use training days only")
    out_of_day = {}
    groups = {}
    for index, (day, holdout) in enumerate(sorted(by_day.items())):
        fit = [r for r in train_rows if r["session_id"] != day]
        model = _fit(matrix(fit, xs), targets(fit), device, SEED + index)
        groups[day] = (sigmoid(forward(model, matrix(holdout, xs))), targets(holdout))
        same_day = [row for row in corpus["items"].values() if row["session_id"] == day]
        out_of_day.update(
            zip(
                (row["chunk_id"] for row in same_day),
                sigmoid(forward(model, matrix(same_day, xs))),
                strict=True,
            )
        )
    threshold = thresholds(groups)
    model = _fit(matrix(train_rows, xs), targets(train_rows), device, SEED + 10)
    model["threshold"] = threshold
    output = work / "models"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "v3_rally.npz"
    save_weights(path, model)
    # Use the persisted, deployable form to produce all validation predictions.
    model = weights(path)
    xv = matrix(val, xs)
    yv = targets(val)
    probs = sigmoid(forward(model, xv))
    cm = confusion(yv, probs >= threshold)
    default = confusion(yv, probs >= 0.5)
    latency = measure(lambda row: sigmoid(forward(model, row)) >= threshold, xv)
    by_source = {}
    for source in sorted({r["video_id"] for r in val}):
        use = np.asarray([r["video_id"] == source for r in val])
        by_source[source] = confusion(yv[use], probs[use] >= threshold)
    ordered = sorted(xs)
    all_prob = sigmoid(forward(model, np.stack([xs[key] for key in ordered])))
    predictions = [
        {
            "chunk_id": chunk,
            "probability": float(value),
            "is_rally": bool(value >= threshold),
            "selection_probability": float(out_of_day.get(chunk, value)),
            "selection_origin": "out_of_training_day" if chunk in out_of_day else "held_out",
        }
        for chunk, value in zip(ordered, all_prob, strict=True)
    ]
    save_jsonl(work / "rally_predictions.jsonl", predictions)
    result = {
        "training_device": torch.cuda.get_device_name() if device == "cuda" else device,
        "inference_device": "workstation CPU, NumPy, batch size 1",
        "torch": torch.__version__,
        "model": "48/16 ReLU MLP",
        "loss": "BCEWithLogitsLoss",
        "positive_weight": POS_WEIGHT,
        "epochs": EPOCHS,
        "updates": int(model["updates"]),
        "parameters": sum(model[k].size for k in model if k.startswith(("weight", "bias"))),
        "seed": SEED,
        "threshold": threshold,
        "threshold_policy": "same threshold retaining 95 percent in each training-day holdout",
        "source_split": split_counts(corpus),
        "validation_session": corpus["validation_session"],
        "calibration_days": {
            key: confusion(labels, scores >= threshold) for key, (scores, labels) in groups.items()
        },
        "validation": cm,
        "validation_at_0_5": default,
        "validation_sources": by_source,
        "latency": latency,
        "miss_target_pass": cm["miss_rate"] < 0.10,
        "latency_target_pass": latency["p95_ms"] < 10,
        "seconds": round(time.perf_counter() - start, 4),
        "checkpoint": str(path),
        "checkpoint_sha256": digest(path),
        "predictions_sha256": digest(work / "rally_predictions.jsonl"),
    }
    save(work / "rally_metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA device is unavailable")
    print(
        json.dumps(train(load(args.root.resolve()), args.work.resolve(), args.device)), flush=True
    )


if __name__ == "__main__":
    main()
