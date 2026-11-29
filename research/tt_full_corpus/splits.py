"""Build one teacher target per window, with entire recording sessions held out."""

import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.tt_cluster_distill.features import FEATURE_NAMES
from research.tt_highlights_v1.common import ASTRA, SOL, digest, read, save, write_text


def session_id(source: dict) -> str:
    if source.get("session_id"):
        return str(source["session_id"])
    match = re.search(r"(?:^|[^0-9])(20[0-9]{6})(?:_|[^0-9]|$)", Path(source["video_path"]).stem)
    return match[1] if match else "undated-recordings"


def partition(plan: dict) -> dict:
    """Assign sessions by original duration before reading any labels."""
    groups = defaultdict(list)
    for source in plan["sources"]:
        groups[session_id(source)].append(source)
    if len(groups) < 2:
        raise ValueError("Validation requires at least two independently identifiable sessions.")
    duration = {key: sum(s["duration"] for s in films) for key, films in groups.items()}
    target = 0.20 * sum(duration.values())
    held_out = min(groups, key=lambda key: (abs(duration[key] - target), key))
    return {
        "policy": "Hold out the whole session closest to 20% of original runtime, before labels.",
        "validation_session": held_out,
        "sessions": {
            key: {
                "videos": sorted(s["video_id"] for s in groups[key]),
                "duration_sec": duration[key],
                "split": "val" if key == held_out else "train",
            }
            for key in sorted(groups)
        },
    }


def training_files(plan: dict, dataset: Path, work: Path) -> dict:
    items = {item["chunk_id"]: item for item in plan["items"]}
    split = partition(plan)
    sessions = {
        vid: (key, group["split"])
        for key, group in split["sessions"].items()
        for vid in group["videos"]
    }
    chosen, seen = {}, set()
    with dataset.open() as labels:
        for line in labels:
            row = json.loads(line)
            chunk = row["chunk_id"]
            tier = row["model_tier"]
            if (chunk, tier) in seen or tier not in (ASTRA, SOL):
                raise ValueError("Duplicate or unknown teacher in the batch dataset.")
            seen.add((chunk, tier))
            item = items[chunk]
            if row["video_id"] != item["video_id"] or row["timestamps"] != item["timestamps"]:
                raise ValueError(f"Label and original window differ for {chunk}")
            if chunk not in chosen or tier == ASTRA:
                chosen[chunk] = row

    by_split = {"train": [], "val": []}
    for chunk, row in sorted(chosen.items()):
        item = items[chunk]
        session, side = sessions[item["video_id"]]
        frame_dir = work / "frames" / chunk / "8"
        proof = read(frame_dir / "frames.json")
        paths = [frame_dir / f"{i:02d}.jpg" for i in range(1, 9)]
        if (
            proof["video_id"] != item["video_id"]
            or proof["source_sha256"] != item["source_sha256"]
            or proof["interval_seconds"] != item["timestamps"]
            or proof["actual_frames"] != 8
            or [digest(path) for path in paths] != proof["sha256"]
        ):
            raise ValueError(f"Student input evidence mismatch for {chunk}")
        teacher_proof = read(
            work / "frames" / chunk / ("12" if row["model_tier"] == ASTRA else "8") / "frames.json"
        )
        if (
            row["frame_sha256"] != teacher_proof["sha256"]
            or row["frame_indices"] != teacher_proof["frame_indices"]
        ):
            raise ValueError(f"Teacher evidence mismatch for {chunk}")
        vector = [float(item["features_vector"][key]) for key in FEATURE_NAMES]
        if (
            not all(math.isfinite(v) for v in vector)
            or type(row["is_rally"]) is not bool
            or not 1 <= row["highlight_score"] <= 10
        ):
            raise ValueError(f"Invalid training features or labels for {chunk}")
        by_split[side].append(
            {
                "video_id": row["video_id"],
                "video_path": item["video_path"],
                "chunk_id": chunk,
                "session_id": session,
                "timestamps": item["timestamps"],
                "kind": item["kind"],
                "cluster_id": item["cluster_id"],
                "inputs": vector,
                "frame_paths": [str(p.resolve()) for p in paths],
                "frame_relpaths": [str(p.relative_to(work)) for p in paths],
                "frame_source_sec": proof["frame_source_sec"],
                "source_sha256": item["source_sha256"],
                "model_tier": row["model_tier"],
                "is_rally": row["is_rally"],
                "highlight_score": row["highlight_score"],
                "tags": row["tags"],
                "reasoning_cot": row["reasoning_cot"],
                "target_is_rally": row.get("target_is_rally"),
                "point_sec": item.get("point_sec"),
                "is_probability_sample": bool(
                    item.get("designed_v3_sample") or item["kind"] == "control"
                ),
            }
        )
    if not all(by_split.values()):
        raise ValueError("There are no labeled windows in one of the preassigned splits.")
    if set(r["video_id"] for r in by_split["train"]) & set(r["video_id"] for r in by_split["val"]):
        raise ValueError("A source leaked between the training and validation sets.")
    # Fit transforms on training data only. Score and teacher observations stay targets/metadata.
    matrix = np.array([row["inputs"] for row in by_split["train"]], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Unexpected input tensor shape")
    split.update(
        feature_order=list(FEATURE_NAMES),
        train_input_mean=matrix.mean(axis=0).tolist(),
        train_input_scale=np.where(matrix.std(axis=0) > 0, matrix.std(axis=0), 1).tolist(),
        dataset_sha256=digest(dataset),
        frame_root_relative_to_dataset=os.path.relpath(work, dataset.parent),
        model_rows=len(seen),
        distinct_chunks=len(chosen),
        target_definition=(
            "is_rally and highlight_score describe the clip. "
            "target_is_rally and point_sec describe the blind target instant."
        ),
        validation_scope=(
            "Original-level holdout for the student. Clustering and sampling used the full corpus."
        ),
        teacher_preference=[ASTRA, SOL],
        files={},
    )
    for side, rows in by_split.items():
        path = dataset.parent / f"{side}.jsonl"
        write_text(
            path,
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        )
        split["files"][side] = {
            "rows": len(rows),
            "sha256": digest(path),
            "teachers": dict(Counter(r["model_tier"] for r in rows)),
        }
    save(dataset.parent / "tt_distill_v1_split.json", split)
    return split
