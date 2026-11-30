"""Recreate the exact V4 out-of-session misses before evaluating a new cascade."""

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4 import features as v4_features
from research.tt_scene_v4 import model as v4_model
from research.tt_scene_v4 import train as v4_train
from research.tt_scene_v5.corpus import WORK
from research.tt_v3_student import corpus
from research.tt_v3_student import features as v3_features


def reproduce_v4(root: Path, device: str) -> dict:
    old = root / v4_features.WORK
    work = root / WORK
    work.mkdir(parents=True, exist_ok=True)
    settings = read(old / "training_receipt.json")
    if digest(old / "train_examples.jsonl") != settings["training_sha256"]:
        raise ValueError("V4 training manifest changed")
    cohort = corpus.load(root)
    prior, _ = v3_features.matrices(cohort, root / v4_features.PREVIOUS)
    signals = v4_features.load(old, cohort)
    observed = corpus.jsonl(old / "train_examples.jsonl")
    local = [signals[r["chunk_id"]] for r in observed]
    original = np.stack([prior[r["chunk_id"]] for r in observed])
    chosen = settings["calibration"]["chosen"]
    x = v4_model.scene_inputs(local, original, chosen["variant"])
    y = np.array([v4_model.CLASSES.index(r["scene_type"]) for r in observed], dtype=np.int64)
    reliability = np.array([r["label_weight"] for r in observed], np.float32)
    group, partitions = v4_train.group_folds(observed, y)
    if group != "session_id":
        raise ValueError("The archived V4 diagnostic did not use out-of-session folds")
    predictions = []
    for index, val in enumerate(partitions):
        head = v4_train.scene_fit(
            x[~val], y[~val], reliability[~val], chosen["hidden"], device, v4_train.SEED + index
        )
        train = [r for r, take in zip(local, ~val, strict=True) if take]
        test = [r for r, take in zip(local, val, strict=True) if take]
        p = v4_model.scene_probabilities(head, x[val])
        guards = v4_model.scene_evidence(test, v4_train.scene_guards(train, y[~val]))
        estimated, accepted, cause = v4_model.gated_scenes(p, chosen["threshold"], guards)
        for j, i in enumerate(np.flatnonzero(val)):
            r = observed[i]
            if r["provenance"] == "local_drill_neighborhood_proxy":
                continue
            item = cohort["items"][r["chunk_id"]]
            predictions.append(
                dict(
                    r,
                    timestamps=item["timestamps"],
                    accepted=bool(accepted[j]),
                    estimated_scene=v4_model.CLASSES[estimated[j]],
                    score=float(p[j, 0]),
                    guard=int(cause[j]),
                )
            )
    counts = Counter((r["scene_type"], r["accepted"]) for r in predictions)
    match = counts["match_play", True] / sum(counts["match_play", j] for j in (True, False))
    drill = counts["drill", True] / sum(counts["drill", j] for j in (True, False))
    previous = settings["calibration"]["guarded_out_of_fold"]
    if not (
        np.isclose(match, previous["match_recall"]) and np.isclose(drill, previous["drill_leakage"])
    ):
        raise ValueError(f"Exact V4 replay differs from the archived results: {(match, drill)}")
    misses = [
        r["chunk_id"] for r in predictions if r["scene_type"] == "match_play" and not r["accepted"]
    ]
    drills = [r["chunk_id"] for r in predictions if r["scene_type"] == "drill" and r["accepted"]]
    if len(drills) != 4:
        raise ValueError("The known four V4 practice mistakes are absent")
    result = {
        "source_receipt_sha256": digest(old / "training_receipt.json"),
        "folds": len(partitions),
        "match_recall": match,
        "drill_leakage": drill,
        "misses": misses,
        "drills": drills,
        "rows": predictions,
    }
    save(work / "v4_exact_replay.json", result)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(1)
    os.umask(0o077)
    run = reproduce_v4(args.root.resolve(), args.device)
    print(f"V4 replay: {len(run['misses'])} matches missed, {len(run['drills'])} drills admitted")


if __name__ == "__main__":
    main()
