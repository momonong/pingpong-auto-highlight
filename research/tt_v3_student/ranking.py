"""Fine-tune V3-Ranker from training-day preferences using margin ranking loss."""

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research.tt_highlights_v1.common import digest, read, save
from research.tt_v3_student.campaign import AUGMENTED, BATCH, FAULT_TAGS
from research.tt_v3_student.clips import overlap
from research.tt_v3_student.corpus import ASTRA, jsonl, load, save_jsonl
from research.tt_v3_student.features import matrices
from research.tt_v3_student.model import forward, measure, normalize, save_weights, weights
from research.tt_v3_student.train import SEED, network

MARGIN = 0.7
EPOCHS = 50
PAIR_LIMIT = 360
FAULT_SYNONYMS = {
    *FAULT_TAGS,
    "illegal_serve",
    "service_fault",
    "missed_return",
    "missed_contact",
    "mis_hit",
    "mishit",
    "ball_into_net",
    "long_miss",
    "wide_miss",
    "unreturned_serve",
}
IDLE_TAGS = {
    "ball_retrieval",
    "dead_wait",
    "idle",
    "toweling",
    "pre_serve_bouncing",
    "between_points",
}
PAIR_RULES = {
    "highlight_over_short": ("highlight", "short"),
    "rally_over_fault": ("rally", "fault"),
    "fault_over_idle": ("fault", "idle"),
}


def canonical(rows: list[dict]) -> dict:
    best = {}
    priorities = {}
    for row in rows:
        key = row["chunk_id"]
        dense = "hard_negative_dense" in row.get("augmentation_roles", ())
        trajectory = "hard_negative_trajectory" in row.get("augmentation_roles", ())
        documented_fault = bool(FAULT_SYNONYMS & tags(row)) or row.get("rally_type") == "失誤"
        if trajectory and not row.get("fault_evidence", {}).get("source_pts"):
            continue
        if dense and not documented_fault:
            continue
        order = (
            row["model_tier"] == ASTRA,
            trajectory,
            dense and documented_fault,
            row["review_batch"] == BATCH,
        )
        if key not in best or order > priorities[key]:
            best[key] = row
            priorities[key] = order
    return best


def tags(row: dict) -> set[str]:
    return {value.lower().replace("-", "_").replace(" ", "_") for value in row["tags"]}


def categories(rows: dict, meta: dict) -> dict:
    groups: dict[str, list[dict]] = {
        key: [] for key in ("highlight", "short", "rally", "fault", "idle", "active_decoy")
    }
    for chunk, row in sorted(rows.items()):
        tag = tags(row)
        score = row["highlight_score"]
        strokes = row.get("visible_strokes")
        is_rally = row["is_rally"]
        corroborated_fault = bool(FAULT_SYNONYMS & tag) or row.get("rally_type") == "失誤"
        directed_hard = "hard_negative" in row.get("augmentation_roles", ())
        if (
            corroborated_fault
            and score <= 5.5
            and (
                row.get("fault_evidence", {}).get("source_pts")
                or not is_rally
                or (isinstance(strokes, int) and strokes <= 2)
            )
            and (directed_hard or meta[chunk]["motion_energy_p85"] > 0)
        ):
            groups["fault"].append(row)
            continue
        if is_rally and score >= 8:
            groups["highlight"].append(row)
        elif is_rally and 4.5 <= score < 8:
            groups["rally"].append(row)
            if isinstance(strokes, int) and 1 <= strokes <= 2 and score <= 6.5:
                groups["short"].append(row)
        elif directed_hard and not is_rally and meta[chunk]["motion_energy_p85"] > 0:
            groups["active_decoy"].append(row)
        elif not is_rally and score <= 2.5 and IDLE_TAGS.intersection(tag):
            groups["idle"].append(row)
    return groups


def _stable_pair(a: str, b: str) -> bytes:
    return hashlib.sha256((a + "/" + b).encode()).digest()


def build_pairs(
    corpus: dict, rows: list[dict], meta: dict, *, permit_decoys: bool = False
) -> tuple[list[dict], dict]:
    train = []
    for row in rows:
        item = corpus["items"][row["chunk_id"]]
        if item["video_id"] != row["video_id"] or item["timestamps"] != row["timestamps"]:
            raise ValueError("A teacher row does not identify its exact source window")
        membership = corpus["membership"][item["video_id"]]
        if row["split"] != membership:
            raise ValueError("An augmented row disagrees with the original split")
        if membership == "train":
            train.append(row)
    groups = categories(canonical(train), meta)
    rules = PAIR_RULES
    if not groups["fault"] and permit_decoys:
        rules = {
            "highlight_over_short": PAIR_RULES["highlight_over_short"],
            "rally_over_active_decoy": ("rally", "active_decoy"),
            "active_decoy_over_idle": ("active_decoy", "idle"),
        }
    result = []
    for name, (left, right) in rules.items():
        pairs = []
        for a in groups[left]:
            viable = [
                b for b in groups[right] if a["chunk_id"] != b["chunk_id"] and overlap(a, b) < 0.20
            ]
            viable.sort(
                key=lambda b: (
                    a["video_id"] != b["video_id"],
                    _stable_pair(a["chunk_id"], b["chunk_id"]),
                )
            )
            for b in viable[:36]:
                pairs.append(
                    {
                        "type": name,
                        "preferred": a["chunk_id"],
                        "other": b["chunk_id"],
                        "preferred_teacher": a["model_tier"],
                        "other_teacher": b["model_tier"],
                    }
                )
        pairs.sort(key=lambda row: _stable_pair(row["preferred"], row["other"]))
        result.extend(pairs[:PAIR_LIMIT])
    return result, {key: len(rows) for key, rows in groups.items()}


def _fit(
    pairs: list[dict],
    xs: dict,
    init: dict,
    device: str,
) -> tuple[dict, dict]:
    torch.manual_seed(SEED + 41)
    center, scale = init["center"], init["scale"]
    keys = sorted({r[k] for r in pairs for k in ("preferred", "other")})
    mapping = {key: i for i, key in enumerate(keys)}
    inputs = np.stack([xs[key] for key in keys])
    vectors = torch.as_tensor(normalize(inputs, center, scale), device=device)
    model = network(inputs.shape[1]).to(device)
    with torch.no_grad():
        layers = [layer for layer in model if isinstance(layer, nn.Linear)]
        for i in range(2):
            layers[i].weight.copy_(torch.as_tensor(init[f"weight{i}"], device=device))
            layers[i].bias.copy_(torch.as_tensor(init[f"bias{i}"], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.02)
    loss_fn = nn.MarginRankingLoss(margin=MARGIN)
    shuffle = np.random.default_rng(SEED)
    grouped = [
        np.asarray(
            [(mapping[r["preferred"]], mapping[r["other"]]) for r in pairs if r["type"] == name]
        )
        for name in sorted({r["type"] for r in pairs})
    ]
    size = max(map(len, grouped))
    iterations = math.ceil(size / 32)
    epoch_loss = []
    for _ in range(EPOCHS):
        total = torch.zeros((), device=device)
        positions = [
            arr[shuffle.choice(len(arr), size, replace=len(arr) < size)] for arr in grouped
        ]
        for i in range(iterations):
            draw = np.concatenate([pos[i * 32 : (i + 1) * 32] for pos in positions])
            batch = torch.as_tensor(draw, device=device, dtype=torch.long)
            positive, negative = (
                model(vectors[batch[:, 0]]).squeeze(1),
                model(vectors[batch[:, 1]]).squeeze(1),
            )
            loss = loss_fn(positive, negative, torch.ones_like(positive))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach()
        epoch_loss.append(float(total) / iterations)
    model.eval()
    out = {"center": center, "scale": scale}
    for i, layer in enumerate(x for x in model if isinstance(x, nn.Linear)):
        out[f"weight{i}"] = layer.weight.detach().cpu().numpy()
        out[f"bias{i}"] = layer.bias.detach().cpu().numpy()
    with torch.inference_mode():
        expected = model(vectors).cpu().numpy().ravel()
    np.testing.assert_allclose(forward(out, inputs), expected, atol=2e-5, rtol=2e-5)
    return out, {
        "first_epoch": epoch_loss[0],
        "last_epoch": epoch_loss[-1],
        "updates": iterations * EPOCHS,
    }


def train(root: Path, work: Path, corpus: dict, device: str) -> dict:
    start = time.perf_counter()
    xs, meta = matrices(corpus, work)
    dataset = root / AUGMENTED
    status = read(
        next(
            work / name
            for name in (
                "campaign_with_trajectory.json",
                "campaign_with_rewatch.json",
                "campaign_status.json",
            )
            if (work / name).is_file()
        )
    )
    if digest(dataset) != status["dataset_sha256"]:
        raise ValueError("Augmented dataset differs from the current OpenAI ledger projection")
    pairs, group_sizes = build_pairs(corpus, jsonl(dataset), meta, permit_decoys=True)
    pair_sizes = dict(Counter(r["type"] for r in pairs))
    output = work / "rank_pairs.jsonl"
    save_jsonl(output, pairs)
    basis = {
        "categories": group_sizes,
        "pair_counts": pair_sizes,
        "target_preference_pairs_complete": set(PAIR_RULES) <= pair_sizes.keys(),
        "pair_sha256": digest(output),
        "dataset_sha256": status["dataset_sha256"],
        "training_device": torch.cuda.get_device_name() if device == "cuda" else device,
    }
    if not pairs:
        raise ValueError("No verified preferences survived the train-only cut")
    rally = work / "models/v3_rally.npz"
    if digest(rally) != read(work / "rally_metrics.json")["checkpoint_sha256"]:
        raise ValueError("Rally initialization differs from the validated model")
    out, loss = _fit(pairs, xs, weights(rally), device)
    path = work / "models/v3_ranker.npz"
    save_weights(path, out)
    out = weights(path)
    ids = sorted(xs)
    scores = forward(out, np.stack([xs[key] for key in ids]))
    predictions = [
        {"chunk_id": key, "score": float(score)} for key, score in zip(ids, scores, strict=True)
    ]
    save_jsonl(work / "rank_predictions.jsonl", predictions)
    x_val = np.stack([xs[r["chunk_id"]] for r in corpus["split"]["val"]])
    latency = measure(lambda row: forward(out, row), x_val)
    result = dict(
        basis,
        loss="MarginRankingLoss",
        margin=MARGIN,
        epochs=EPOCHS,
        optimization=loss,
        seconds=round(time.perf_counter() - start, 4),
        checkpoint=str(path),
        checkpoint_sha256=digest(path),
        initialization_sha256=digest(rally),
        predictions_sha256=digest(work / "rank_predictions.jsonl"),
        inference_latency_ms=latency,
    )
    save(work / "rank_metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA device is unavailable")
    root = args.root.resolve()
    print(json.dumps(train(root, args.work.resolve(), load(root), args.device)), flush=True)


if __name__ == "__main__":
    main()
