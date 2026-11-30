"""Fit the local cascade using source-disjoint training and calibration."""

import argparse
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4 import features, model, review, support
from research.tt_v3_student import corpus as v3
from research.tt_v3_student import features as v3_features
from research.tt_v3_student import model as v3_model
from research.tt_v3_student.ranking import FAULT_SYNONYMS, canonical

SEED = 20261130
SCENE_EPOCHS = 96
IDLE_TAGS = {
    "idle",
    "waiting",
    "dead_wait",
    "ball_retrieval",
    "downtime",
    "dead_time",
    "between_points",
    "no_visible_strokes",
}
VARIANTS = (
    ("scene_signals", 0),
    ("scene_signals", 12),
    ("scene_and_flow", 0),
    ("scene_and_flow", 12),
    ("point_structure", 0),
    ("point_structure", 12),
    ("point_structure_and_flow", 0),
    ("point_structure_and_flow", 12),
)


def consensus(rows: list[dict]) -> dict:
    by_chunk = defaultdict(dict)
    signals = dict(zip(review.CLASSES, review.SIGNALS, strict=False))
    for row in rows:
        by_chunk[row["chunk_id"]][row["model_tier"]] = row

    def strong(row):
        return (
            row is not None
            and row["scene_type"] in signals
            and row["signal"] == signals[row["scene_type"]]
            and row["confidence"] >= 0.78
            and not row["contextual_only"]
        )

    result = {}
    for chunk, labels in by_chunk.items():
        primary, second = labels.get(review.SOL), labels.get(review.ASTRA)
        if second is not None and (
            strong(second)
            and (
                primary is None
                or second["scene_type"] == primary["scene_type"]
                or second["confidence"] >= 0.86
            )
        ):
            result[chunk] = second
        elif strong(primary) and (
            second is None or not strong(second) or second["scene_type"] == primary["scene_type"]
        ):
            result[chunk] = primary
    return result


def midpoint(item):
    return sum(item["timestamps"].values()) * 0.5


def local_drill_neighbors(cohort: dict, labels: dict, signals: dict) -> list[dict]:
    by_source = defaultdict(list)
    for row in labels.values():
        if row["split"] == "train":
            by_source[row["video_id"]].append(row)
    added = []
    for key, item in cohort["items"].items():
        if key in labels or item["kind"] != "candidate":
            continue
        candidates = by_source.get(item["video_id"], [])
        if not candidates:
            continue
        center = midpoint(item)
        anchor = min(candidates, key=lambda r: abs(midpoint(r) - center))
        if anchor["scene_type"] != "drill" or abs(midpoint(anchor) - center) > 19.0:
            continue
        local = signals[key]["rhythm"]
        reference = signals[anchor["chunk_id"]]["rhythm"]
        if (
            local["valid_intervals"] < 4
            or reference["density"] < 0.6
            or abs(local["density"] - reference["density"]) > 0.32
            or abs((local["gap_mean_seconds"] or 0) - (reference["gap_mean_seconds"] or 0)) > 0.20
        ):
            continue
        added.append(
            {
                "chunk_id": key,
                "video_id": item["video_id"],
                "session_id": item["session_id"],
                "scene_type": "drill",
                "provenance": "local_drill_neighborhood_proxy",
                "label_weight": 0.38,
                "highlight_score": None,
                "anchor_chunk_id": anchor["chunk_id"],
            }
        )
    return added


def materialize(cohort: dict, labels: dict, old: dict, signals: dict | None = None) -> list[dict]:
    entries = []
    for chunk, row in labels.items():
        item = cohort["items"][chunk]
        if item["video_id"] != row["video_id"] or item["timestamps"] != row["timestamps"]:
            raise ValueError("Scene label does not identify the frozen original window")
        if row["split"] != cohort["membership"][item["video_id"]]:
            raise ValueError("Scene row crosses the frozen source split")
        if row["split"] == "train":
            entries.append(
                dict(
                    chunk_id=chunk,
                    video_id=row["video_id"],
                    session_id=item["session_id"],
                    scene_type=row["scene_type"],
                    provenance=row["model_tier"],
                    label_weight=row["confidence"],
                    highlight_score=old.get(chunk, {}).get("highlight_score"),
                )
            )
    if signals is not None:
        entries.extend(local_drill_neighbors(cohort, labels, signals))
    covered = {r["chunk_id"] for r in entries}
    idle = defaultdict(list)
    for chunk, row in old.items():
        item = cohort["items"][chunk]
        tags = set(row["tags"])
        if (
            chunk not in labels
            and chunk not in covered
            and cohort["membership"][row["video_id"]] == "train"
            and not row["is_rally"]
            and row["confidence"] >= 0.86
            and row["highlight_score"] <= 3.0
            and row.get("visible_strokes") in (None, 0)
            and IDLE_TAGS.intersection(tags)
            and not FAULT_SYNONYMS.intersection(tags)
            and row.get("rally_type") != "失誤"
        ):
            idle[row["video_id"]].append(
                dict(
                    chunk_id=chunk,
                    video_id=row["video_id"],
                    session_id=item["session_id"],
                    scene_type="idle",
                    provenance="v3_idle_proxy",
                    label_weight=0.60 * row["confidence"],
                    highlight_score=None,
                )
            )
    for rows in idle.values():
        rows.sort(key=lambda r: (-r["label_weight"], r["chunk_id"]))
        quiet = rows[:12]
        hard = sorted(
            rows[12:],
            key=lambda r: -signals[r["chunk_id"]]["rhythm"]["density"] if signals else 0,
        )[:13]
        entries.extend(quiet + hard)
    return sorted(entries, key=lambda r: r["chunk_id"])


def scene_fit(x, y, reliability, hidden, device, seed) -> dict:
    torch.manual_seed(seed)
    center, scale = v3_model.scaler(x)
    vector = torch.as_tensor(v3_model.normalize(x, center, scale), device=device)
    target = torch.as_tensor(y, device=device)
    counts = np.bincount(y, weights=reliability, minlength=len(model.CLASSES))
    balance = np.power(counts.clip(1), -0.60)
    importance = torch.as_tensor(balance[y] * reliability, dtype=torch.float32, device=device)
    head = (
        nn.Sequential(
            nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Dropout(0.18), nn.Linear(hidden, 3)
        )
        if hidden
        else nn.Sequential(nn.Linear(x.shape[1], 3))
    ).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.018, weight_decay=0.055)
    for _ in range(SCENE_EPOCHS):
        loss = (
            F.cross_entropy(head(vector), target, reduction="none") * importance
        ).sum() / importance.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    head.eval()
    result = dict(center=center, scale=scale)
    layers = [layer for layer in head if isinstance(layer, nn.Linear)]
    for name, layer in zip(("hidden", "output") if hidden else ("output",), layers, strict=True):
        result[name + "_weight"] = layer.weight.detach().cpu().numpy()
        result[name + "_bias"] = layer.bias.detach().cpu().numpy()
    with torch.inference_mode():
        expected = F.softmax(head(vector), dim=1).cpu().numpy()
    np.testing.assert_allclose(model.scene_probabilities(result, x), expected, rtol=1e-5, atol=1e-6)
    return result


def group_folds(rows: list[dict], y: np.ndarray) -> tuple[str, list[np.ndarray]]:
    for name in ("session_id", "video_id"):
        group = np.array([r[name] for r in rows])
        unique = sorted(set(group))
        folds = [group == key for key in unique]
        if len(folds) >= 2 and all(len(set(y[~val])) == len(model.CLASSES) for val in folds):
            return name, folds
    return "unavailable", []


def scene_guards(local: list[dict], target: np.ndarray) -> dict:
    matches = [r for r, y in zip(local, target, strict=True) if y == 0]
    density = [r["rhythm"]["density"] for r in matches]
    contrast = [r["rhythm"]["density"] - r["context_rhythm"]["density"] for r in matches]
    regularity = [
        max(r["rhythm"]["gap_variance_sec2"], r["context_rhythm"]["gap_variance_sec2"])
        for r in matches
        if r["rhythm"]["valid_intervals"] >= 5 and r["context_rhythm"]["valid_intervals"] >= 8
    ]
    return {
        "low_density": float(np.quantile(density, 0.40)),
        "minimum_contrast": float(np.clip(np.quantile(contrast, 0.15), 0.015, 0.10)),
        "periodic_variance": float(np.quantile(regularity, 0.05)) if len(regularity) >= 5 else 0.0,
    }


def gate_stats(y: np.ndarray, p: np.ndarray, threshold: float, evidence=None) -> dict:
    if evidence is None:
        evidence = np.zeros(len(y), np.int8)
    predicted, selected, _ = model.gated_scenes(p, threshold, evidence)
    positives = [float(selected[y == k].mean()) for k in range(len(model.CLASSES))]
    macro = float(np.mean([np.mean(predicted[y == k] == k) for k in range(len(model.CLASSES))]))
    return dict(
        zip(("match_recall", "drill_leakage", "idle_leakage"), positives, strict=True),
        macro_recall=macro,
    )


def calibrate(rows, local, old_x, device):
    target = np.asarray([model.CLASSES.index(r["scene_type"]) for r in rows], dtype=np.int64)
    reliability = np.asarray([r["label_weight"] for r in rows], dtype=np.float32)
    group, folds = group_folds(rows, target)
    measured = np.asarray([r["provenance"] != "local_drill_neighborhood_proxy" for r in rows])
    trials = []
    out_of_fold = {}
    evidence = np.zeros(len(target), np.int8)
    for val in folds:
        own_training = [r for r, take in zip(local, ~val, strict=True) if take]
        evaluated = [r for r, take in zip(local, val, strict=True) if take]
        evidence[val] = model.scene_evidence(evaluated, scene_guards(own_training, target[~val]))
    for variant, hidden in VARIANTS:
        if not folds:
            break
        x = model.scene_inputs(local, old_x, variant)
        probability = np.zeros((len(x), 3), np.float32)
        for index, val in enumerate(folds):
            training = scene_fit(
                x[~val], target[~val], reliability[~val], hidden, device, SEED + index
            )
            probability[val] = model.scene_probabilities(training, x[val])
        out_of_fold[variant, hidden] = probability
        for threshold in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            stats = gate_stats(target[measured], probability[measured], threshold)
            good = (
                stats["match_recall"] >= 0.72
                and stats["drill_leakage"] <= 0.25
                and stats["idle_leakage"] <= 0.10
            )
            utility = (
                stats["match_recall"]
                - 1.10 * stats["drill_leakage"]
                - 0.80 * stats["idle_leakage"]
                + 0.20 * stats["macro_recall"]
            )
            trials.append(
                dict(
                    variant=variant,
                    hidden=hidden,
                    threshold=threshold,
                    targets_met=good,
                    utility=utility,
                    **stats,
                )
            )
    chosen = (
        max(trials, key=lambda r: (r["targets_met"], r["utility"], -r["hidden"], r["threshold"]))
        if trials
        else {
            "variant": "scene_signals",
            "hidden": 0,
            "threshold": 0.65,
            "targets_met": None,
        }
    )
    x = model.scene_inputs(local, old_x, chosen["variant"])
    final = scene_fit(x, target, reliability, chosen["hidden"], device, SEED)
    guarded = None
    if folds:
        p = out_of_fold[chosen["variant"], chosen["hidden"]]
        guarded = gate_stats(target[measured], p[measured], chosen["threshold"], evidence[measured])
    return final, {
        "grouping": group,
        "fold_count": len(folds),
        "chosen": chosen,
        "guarded_out_of_fold": guarded,
        "scene_guards": scene_guards(local, target),
        "trials": trials,
        "targets": {"match_recall_min": 0.72, "drill_leakage_max": 0.25, "idle_leakage_max": 0.10},
    }


def fit_ranker(
    root: Path,
    rows: list[dict],
    local: list[dict],
    old_x: np.ndarray,
    device: str,
    *,
    fold_baseline: dict | None = None,
) -> tuple[dict, dict]:
    start = time.monotonic()
    keep = np.array(
        [r["scene_type"] == "match_play" and r["highlight_score"] is not None for r in rows]
    )
    matched = [r for r, active in zip(rows, keep, strict=True) if active]
    if len(matched) < 3:
        raise ValueError("Too few trusted match labels to fit the V4 quality head")
    prior_work = root / features.PREVIOUS
    path = prior_work / "models/v3_ranker.npz"
    if fold_baseline is None:
        if digest(path) != read(prior_work / "rank_metrics.json")["checkpoint_sha256"]:
            raise ValueError("The V3 baseline ranker has changed")
        base = v3_model.weights(path)
        initialization = digest(path)
    else:
        base = fold_baseline
        initialization = None
    raw = v3_model.forward(base, old_x[keep])
    q = model.quality_features([r for r, active in zip(local, keep, strict=True) if active])
    center, scale = v3_model.scaler(q)
    raw_center, raw_scale = v3_model.scaler(raw)
    x = torch.as_tensor(v3_model.normalize(q, center, scale), device=device)
    logit = torch.as_tensor(v3_model.normalize(raw, raw_center, raw_scale), device=device)
    target = torch.tensor(
        [r["highlight_score"] for r in matched], dtype=torch.float32, device=device
    )
    confidence = torch.tensor(
        [r["label_weight"] for r in matched], dtype=torch.float32, device=device
    )
    preferred, secondary = torch.where(target[:, None] >= target[None, :] + 0.8)
    weights = nn.Parameter(torch.zeros(x.shape[1], device=device))
    correction = nn.Parameter(torch.zeros((), device=device))
    intercept = nn.Parameter(target.median().detach())
    log_slope = nn.Parameter(torch.zeros((), device=device))
    optimizer = torch.optim.AdamW(
        [weights, correction, intercept, log_slope], lr=0.035, weight_decay=0.01
    )
    for _ in range(140):
        predicted = (
            intercept + F.softplus(log_slope) * logit + 0.55 * torch.tanh(x @ weights + correction)
        )
        loss = (F.smooth_l1_loss(predicted, target, reduction="none") * confidence).mean()
        if len(preferred):
            loss = loss + 0.25 * F.relu(0.32 - predicted[preferred] + predicted[secondary]).mean()
        loss = loss + 0.075 * weights.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    result = {
        "base": base,
        "center": center,
        "scale": scale,
        "score_center": raw_center,
        "score_scale": raw_scale,
        "intercept": intercept.item(),
        "slope": F.softplus(log_slope).item(),
        "weight": weights.detach().cpu().numpy(),
        "bias": correction.item(),
    }
    return result, {
        "training_match_windows": len(matched),
        "training_review_pairs": len(preferred),
        "training_files": len({r["video_id"] for r in matched}),
        "training_loss": loss.item(),
        "v3_initialization_sha256": initialization,
        "seconds": round(time.monotonic() - start, 3),
    }


def train(root: Path, work: Path, cohort: dict, device: str) -> dict:
    previous = root / features.PREVIOUS
    scene_signals = features.load(work, cohort)
    old_features, _ = v3_features.matrices(cohort, previous)
    label_status = read(work / "review_status.json")
    dataset = root / review.DATASET
    if label_status["smoke_only"] or digest(dataset) != label_status["dataset_sha256"]:
        raise ValueError("Complete the metered scene review before training on its projection")
    raw = v3.jsonl(dataset)
    support_directory = work / support.DIRECTORY
    support_hash = None
    if (support_directory / "plan.json").is_file():
        extra_status = read(support_directory / "review_status.json")
        added_dataset = root / support.DATASET
        support_hash = digest(added_dataset)
        if extra_status["dataset_sha256"] != support_hash or extra_status["smoke_only"]:
            raise ValueError("Training support projection changed")
        supplemental = v3.jsonl(added_dataset)
        if {r["chunk_id"] for r in raw} & {r["chunk_id"] for r in supplemental}:
            raise ValueError("Training support repeats original API candidates")
        if any(cohort["membership"][r["video_id"]] != "train" for r in supplemental):
            raise ValueError("Training support did not stay within its original split")
        raw.extend(supplemental)
    gold = consensus(raw)
    old = canonical(v3.jsonl(root / review.PRIOR_DATASET))
    examples = materialize(cohort, gold, old, scene_signals)
    seen = Counter(r["scene_type"] for r in examples)
    if set(seen) != set(model.CLASSES) or min(seen.values()) < 3:
        raise ValueError(f"V4 needs at least three training labels per scene. Seen {dict(seen)}")
    train_x = np.stack([old_features[r["chunk_id"]] for r in examples])
    train_local = [scene_signals[r["chunk_id"]] for r in examples]
    scene, calibration = calibrate(examples, train_local, train_x, device)
    rank, ranking = fit_ranker(root, examples, train_local, train_x, device)
    selected = calibration["chosen"]
    trained = dict(
        variant=selected["variant"],
        threshold=selected["threshold"],
        scene=scene,
        ranker=rank,
        scene_guards=calibration["scene_guards"],
    )
    models = work / "models"
    models.mkdir(exist_ok=True)
    artifact = models / "v4_ranker.npz"
    model.save(artifact, trained)
    published = model.load(artifact)
    ids = sorted(cohort["items"])
    x = np.stack([old_features[k] for k in ids])
    signals = [scene_signals[k] for k in ids]
    inferred = model.predict(published, signals, x)
    golden_keys = set(gold)
    old_scores = v3_model.forward(rank["base"], x)
    predictions = []
    for i, key in enumerate(ids):
        item = cohort["items"][key]
        scene = model.CLASSES[inferred["classification"][i]]
        admitted = bool(inferred["admitted"][i])
        guard = int(inferred["scene_guard"][i])
        decision = (
            "admitted_match"
            if admitted
            else "below_match_threshold"
            if scene == "match_play"
            else "excluded_" + scene
        )
        if guard:
            decision = ("", "persistent_periodic_exchange", "insufficient_acoustic_contrast")[guard]
        predictions.append(
            {
                "chunk_id": key,
                "video_id": item["video_id"],
                "timestamps": item["timestamps"],
                "split": cohort["membership"][item["video_id"]],
                "kind": item["kind"],
                "scene_type": scene,
                "scene_probabilities": dict(
                    zip(model.CLASSES, inferred["probabilities"][i].astype(float), strict=True)
                ),
                "match_admitted": admitted,
                "highlight_score": float(inferred["scores"][i]),
                "stage2_evaluated": admitted,
                "v3_raw_score": float(old_scores[i]),
                "decision": decision,
                "scene_teacher": gold[key]["scene_type"] if key in golden_keys else None,
            }
        )
    v3.save_jsonl(work / "train_examples.jsonl", examples)
    v3.save_jsonl(work / "predictions.jsonl", predictions)
    val = np.array([r["split"] == "val" for r in predictions])
    probe = list(np.flatnonzero(val))
    timing = v3_model.measure(
        lambda i: model.predict(published, [signals[i]], x[i : i + 1]), np.array(probe)
    )
    receipt = {
        "cohort_sha256": cohort["archive_sha256"],
        "dataset_sha256": label_status["dataset_sha256"],
        "training_support_sha256": support_hash,
        "feature_sha256": digest(work / "features.json"),
        "model": str(artifact),
        "model_sha256": digest(artifact),
        "predictions_sha256": digest(work / "predictions.jsonl"),
        "training_sha256": digest(work / "train_examples.jsonl"),
        "training_device": torch.cuda.get_device_name() if device == "cuda" else device,
        "training_scene_counts": dict(seen),
        "training_source_counts": dict(Counter(r["provenance"] for r in examples)),
        "prediction_count": len(predictions),
        "consensus_counts": dict(Counter(r["scene_type"] for r in gold.values())),
        "calibration": calibration,
        "ranker": ranking,
        "penalty": model.PENALTY,
        "cpu_inference_latency_ms": timing,
        "heldout_scene_teacher_count": sum(r["split"] == "val" for r in gold.values()),
    }
    save(work / "training_receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA required for this run")
    root = args.root.resolve()
    result = train(root, root / features.WORK, v3.load(root), args.device)
    print(
        result["training_device"],
        result["training_scene_counts"],
        result["calibration"]["chosen"],
        flush=True,
    )


if __name__ == "__main__":
    main()
