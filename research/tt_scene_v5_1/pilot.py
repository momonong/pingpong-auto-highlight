"""Measure the independent fallback on the original five-fold V5 reference."""

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pingpong_highlight.pipeline import scene_global, scene_ranker, scene_vision
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v5 import corpus, train
from research.tt_scene_v5_1.diagnose import SESSION, WORK
from research.tt_scene_v5_1.prepare import FEATURES_FILE
from research.tt_v3_student.corpus import jsonl, save_jsonl

SCENE = scene_ranker.CLASSES
TARGETS = (0.80, 0.10)


def fallback_head(values, target, rows, device, seed, *, hidden, audio_weight):
    center, spread = train.scaler(values)
    boosted = (5, 6, 7, 8, 9, 10, 16)
    spread[list(boosted)] /= audio_weight
    data = torch.as_tensor(scene_ranker.scale_inputs(values, center, spread), device=device)
    labels = torch.as_tensor(target, device=device)
    classes = np.bincount(target, minlength=len(SCENE)).clip(1)
    support = Counter((r["session_id"], int(t)) for r, t in zip(rows, target, strict=True))
    weights = np.array(
        [
            r["label_weight"] / (classes[t] ** 0.65 * support[r["session_id"], int(t)] ** 0.3)
            for r, t in zip(rows, target, strict=True)
        ],
        dtype=np.float32,
    )
    importance = torch.as_tensor(weights / weights.mean(), device=device)
    torch.manual_seed(seed)
    model = train.dense(values.shape[1], hidden, len(SCENE)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.021, weight_decay=0.11)
    for _ in range(85):
        loss = (F.cross_entropy(model(data), labels, reduction="none") * importance).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return train.portable(model, center, spread)


def fit_controls(values, cadence, regularity, rows, target, device, seed):
    sessions = np.asarray([r["session_id"] for r in rows])
    reference = np.array([r["benchmark"] for r in rows], dtype=bool)
    selected = None
    for hidden in (0, 12):
        for audio_weight in (1.3, 1.8):
            predictions = np.full((len(rows), len(SCENE)), np.nan, dtype=np.float32)
            veto = np.zeros(len(rows), dtype=bool)
            for i, date in enumerate(sorted(set(sessions))):
                own = sessions == date
                train_rows = [r for r, take in zip(rows, ~own, strict=True) if take]
                head = fallback_head(
                    values[~own],
                    target[~own],
                    train_rows,
                    device,
                    seed + i,
                    hidden=hidden,
                    audio_weight=audio_weight,
                )
                predictions[own] = scene_ranker.probabilities(head, values[own])
                cadence_head, cutoff = train.fit_cadence(
                    cadence[~own],
                    regularity[~own],
                    target[~own],
                    train_rows,
                )
                veto[own] = scene_ranker.cadence_veto(
                    cadence_head,
                    cadence[own],
                    regularity[own],
                    cutoff,
                )
            valid = reference & np.isfinite(predictions).all(axis=1)
            for threshold in np.arange(0.33, 0.75, 0.04):
                for margin in (0.0, 0.06, 0.12):
                    admitted = scene_ranker.match_policy(predictions, threshold, margin) & ~veto
                    outcomes = train.outcomes(admitted, target, valid)
                    match, drill, idle = (outcomes[k]["rate"] for k in SCENE)
                    shortfall = max(0, TARGETS[0] - match) + max(0, drill - TARGETS[1])
                    grade = (shortfall == 0, -shortfall, match - 1.15 * drill - 0.3 * idle)
                    controls = dict(
                        threshold=float(threshold),
                        margin=margin,
                        hidden=hidden,
                        audio_weight=audio_weight,
                        inner=outcomes,
                    )
                    if selected is None or grade > selected[0]:
                        selected = grade, controls
    controls = selected[1]
    head = fallback_head(
        values,
        target,
        rows,
        device,
        seed,
        hidden=controls["hidden"],
        audio_weight=controls["audio_weight"],
    )
    return head, controls


def run(root: Path, device: str) -> dict:
    work = root / WORK
    old = root / corpus.WORK
    manifest = corpus.source_manifest(root)
    records = jsonl(old / "merged_reference.jsonl")
    prior = {r["chunk_id"]: r for r in jsonl(old / "loso_predictions.jsonl")}
    file = work / FEATURES_FILE
    receipt = read(file.with_suffix(".json"))
    if (
        receipt["schema"] != scene_global.VERSION
        or receipt["sha256"] != digest(file)
        or receipt["reference_sha256"] != digest(old / "merged_reference.jsonl")
    ):
        raise ValueError("V5.1 fallback feature evidence changed")
    with np.load(file, allow_pickle=False) as data:
        entries = dict(zip(data["ids"], data["values"], strict=True))
    names = [row["chunk_id"] for row in records]
    x = np.stack([entries[name] for name in names])
    _, cadence, regularity, _ = train.studio_features(old, manifest, records, names)
    y = np.array([SCENE.index(es["scene_type"]) for es in records])
    geography = read(old / "geometry.json")
    assessments = {
        vid: scene_vision.assess_corners(np.asarray(value["corners"]), 1.0, "source-bound")
        for vid, value in geography.items()
    }
    result = {}
    all_predictions = []
    for fold, (date, training, holdout) in enumerate(corpus.folds(records, manifest)):
        rows = [records[i] for i in training]
        measured = np.array([records[i]["benchmark"] for i in holdout], dtype=bool)
        head, controls = fit_controls(
            x[training],
            cadence[training],
            regularity[training],
            rows,
            y[training],
            device,
            train.SEED + fold * 17,
        )
        cadence_head, cutoff = train.fit_cadence(
            cadence[training],
            regularity[training],
            y[training],
            rows,
        )
        values = scene_ranker.probabilities(head, x[holdout])
        veto = scene_ranker.cadence_veto(
            cadence_head,
            cadence[holdout],
            regularity[holdout],
            cutoff,
        )
        fallback = (
            scene_ranker.match_policy(values, controls["threshold"], controls["margin"]) & ~veto
        )
        deployed = np.zeros(len(holdout), dtype=bool)
        for row_index, i in enumerate(holdout):
            if not measured[row_index]:
                continue
            item = records[i]
            geometry = assessments[item["video_id"]]
            applied = not geometry.use_geometry
            deployed[row_index] = (
                fallback[row_index] if applied else prior[item["chunk_id"]]["v5"]["admitted"]
            )
            all_predictions.append(
                item
                | {
                    "geometry_confidence": geometry.confidence,
                    "applied_fallback": applied,
                    "fallback_admitted": bool(fallback[row_index]),
                    "fallback_match_confidence": float(values[row_index, 0]),
                    "initial_v5_admitted": prior[item["chunk_id"]]["v5"]["admitted"],
                    "routed_admitted": bool(deployed[row_index]),
                }
            )
        primary = train.outcomes(fallback, y[holdout], measured)
        routed = train.outcomes(deployed, y[holdout], measured)
        result[date] = {"fallback_only": primary, "routed": routed, "controls": controls}
        print(date, routed, flush=True)
    target = np.asarray([SCENE.index(r["scene_type"]) for r in all_predictions])
    admitted = np.asarray([r["routed_admitted"] for r in all_predictions], dtype=bool)
    summary = {
        "folds": result,
        "aggregate": train.outcomes(admitted, target, np.ones(len(admitted), dtype=bool)),
        "11_28_fallback_gate": result[SESSION]["fallback_only"]["match_play"]["rate"] >= 0.70,
        "features_sha256": receipt["sha256"],
    }
    save_jsonl(work / "pilot_predictions.jsonl", all_predictions)
    save(work / "pilot_receipt.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    results = run(args.root.resolve(), args.device)
    print(results["aggregate"], results["11_28_fallback_gate"], flush=True)


if __name__ == "__main__":
    main()
