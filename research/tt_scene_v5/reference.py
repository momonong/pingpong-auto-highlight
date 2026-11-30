"""Build source-bound reference rows, preserving label provenance and unresolved cases."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4 import features as v4
from research.tt_scene_v4 import review as v4_review
from research.tt_scene_v4 import train as v4_train
from research.tt_scene_v5 import corpus, review
from research.tt_v3_student import corpus as prior
from research.tt_v3_student import evaluate
from research.tt_v3_student import features as v3
from research.tt_v3_student.ranking import canonical

SCENE = {
    "match": "match_play",
    "practice": "warm_up_drill",
    "idle": "idle",
    "drill": "warm_up_drill",
}


def observed_score(row: dict) -> tuple | None:
    if (
        row["scene_type"] not in review.SCENES[:-1]
        or row["confidence"] < 0.75
        or row.get("contextual_only", False)
    ):
        return None
    expected = {
        "match_play": "point_sequence",
        "warm_up_drill": "repeated_exchange",
        "idle": "no_play",
    }
    if row["signal"] != expected[row["scene_type"]]:
        return None
    return row["scene_type"], row["highlight_score"]


def labeled(root: Path, windows: dict) -> tuple[list[dict], dict]:
    work = root / corpus.WORK
    status = read(work / "review_status.json")
    if status["smoke"] or status["dataset_sha256"] != digest(root / corpus.DATASET):
        raise ValueError("V5 journal projection changed or its plan is still running")
    rows = prior.jsonl(root / corpus.DATASET)
    old = canonical(prior.jsonl(root / v4_review.PRIOR_DATASET))
    from_v4 = v4_train.consensus(
        prior.jsonl(root / v4_review.DATASET)
        + prior.jsonl(root / "dataset/tt_scene_distill_v4_training_support.jsonl")
    )
    collected = defaultdict(dict)
    for row in rows:
        key = row["chunk_id"]
        item = windows[key]
        if (
            row["video_id"] != item["video_id"]
            or row["session_id"] != item["session_id"]
            or row["timestamps"] != item["timestamps"]
            or row["source_sha256"] != item["source_sha256"]
        ):
            raise ValueError("An OpenAI review no longer matches its original capture interval")
        collected[key][row["model_tier"]] = row
    labels = {}
    disagreements = []

    def set_label(key, label, score, origin, weight, benchmark=True, source=None):
        item = windows[key]
        labels[key] = {
            "chunk_id": key,
            "video_id": item["video_id"],
            "session_id": item["session_id"],
            "timestamps": item["timestamps"],
            "scene_type": label,
            "quality": float(score) if score is not None and label == "match_play" else None,
            "legacy_quality": old.get(key, {}).get("highlight_score", score),
            "provenance": origin,
            "label_weight": weight,
            "benchmark": benchmark,
            "observation": source.get("brief_reason") if source else None,
            "response_id": source.get("response_id") if source else None,
        }

    for key, row in from_v4.items():
        scene = SCENE.get(row["scene_type"], row["scene_type"])
        set_label(
            key, scene, old.get(key, {}).get("highlight_score"), "v4_scene_api", 0.85, source=row
        )
    for key, tiers in collected.items():
        sol, astra = tiers.get(review.SOL), tiers.get(review.ASTRA)
        a, b = (observed_score(r) if r else None for r in (sol, astra))
        if a and b and a[0] != b[0]:
            disagreements.append({"chunk_id": key, "sol": a[0], "astra": b[0]})
            if key in labels or astra["confidence"] < 0.86:
                continue
        selected, evidence = (b, astra) if b else (a, sol)
        if selected:
            tag = "v5_agreement" if a and b and a[0] == b[0] else "v5_" + evidence["model_tier"]
            weight = 1.0 if tag == "v5_agreement" else 0.91
            set_label(key, *selected, tag, weight, source=evidence)

    _, _, blind = evaluate.read_human(root / v4.PREVIOUS, None)
    for human in blind["clips"]:
        label = SCENE[human["group"]]
        set_label(human["chunk_id"], label, human["score"], "human_original_blind", 1.3)

    v4_examples = prior.jsonl(root / v4.WORK / "train_examples.jsonl")
    for row in v4_examples:
        key = row["chunk_id"]
        if key not in labels and row["provenance"] == "v3_idle_proxy":
            set_label(key, "idle", None, "v3_idle_proxy", 0.48, benchmark=False)

    stats = {
        "source_projection_sha256": status["dataset_sha256"],
        "v5_observations": len(rows),
        "source_counts": dict(Counter(row["provenance"] for row in labels.values())),
        "reference_scene_counts": dict(
            Counter(row["scene_type"] for row in labels.values() if row["benchmark"])
        ),
        "disagreements": disagreements,
        "reviewed_but_unresolved": sorted(set(collected).difference(labels)),
    }
    ordered = sorted(
        labels.values(), key=lambda r: (r["session_id"], r["video_id"], r["timestamps"]["start"])
    )
    prior.save_jsonl(work / "merged_reference.jsonl", ordered)
    save(work / "reference_receipt.json", stats)
    return ordered, stats


def legacy(root: Path, windows: dict, keys: set[str]) -> tuple[dict, dict]:
    former = prior.load(root)
    old_vectors, _ = v3.matrices(former, root / v4.PREVIOUS)
    old_v4 = v4.load(root / v4.WORK, former)
    requested = {key for key in keys if key not in old_vectors}
    for source in corpus.source_manifest(root)["sources"].values():
        video = source["video_id"]
        pending = [windows[key] for key in sorted(requested) if windows[key]["video_id"] == video]
        if not pending:
            continue
        if source["origin"] != "studio_archive":
            raise ValueError("V3/V4 fixed original features are absent for the requested window")
        path = root / corpus.WORK / "legacy" / f"{video}.npz"
        if read(path.with_suffix(".json"))["sha256"] != digest(path):
            raise ValueError("Archival comparison features have changed")
        with np.load(path, allow_pickle=False) as f:
            motion, audio_t, mel, hits, positions = (
                f[key] for key in ("motion", "audio_t", "logmel", "hits", "positions")
            )
            if len(mel):
                mel = mel - np.median(mel, axis=0)
            energy = v4.energy_track(motion)
            for item in pending:
                key = item["chunk_id"]
                old_vectors[key], _ = v3.window(item, motion, audio_t, mel, hits)
                old_v4[key] = v4.window(item, source["duration"], positions, energy, hits)
    return old_vectors, old_v4
