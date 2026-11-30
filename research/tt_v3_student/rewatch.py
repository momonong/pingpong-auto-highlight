"""Resolve genuine faults in the original hard-negative draw with denser frame evidence."""

import argparse
import os
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save
from research.tt_v3_student.campaign import (
    AUGMENTED,
    BATCH,
    CAP,
    KEY_REF,
    PLANS,
    api_key,
    read_ledger,
)
from research.tt_v3_student.corpus import ASTRA, V3, jsonl, load, save_jsonl
from research.tt_v3_student.features import FEATURE_VERSION, FPS, matrices
from research.tt_v3_student.ranking import FAULT_SYNONYMS, build_pairs, tags

DENSE_BATCH = "tt_v3_student_fault_rewatch"
DENSE_DIR = "openai-fault-rewatch"
DENSE_LIMIT = 20
TRAJECTORY_BATCH = "tt_v3_student_fault_trajectory"
TRAJECTORY_DIR = "openai-fault-trajectory"
TRAJECTORY_STATUS = "campaign_with_trajectory.json"


def _event(times: dict, motion: np.ndarray, hits: np.ndarray) -> tuple[dict, float] | None:
    start, end = times["start"], times["end"]
    steps = np.arange(len(motion)) / FPS
    # Use the louder side near a verified transient, with an abrupt loss of movement after it.
    activity = np.maximum(motion[:, 0], motion[:, 4])
    proposals = []
    for peak in hits[(hits >= start + 0.40) & (hits <= end - 0.40)]:
        left, middle, right = np.searchsorted(steps, [peak - 0.7, peak + 0.23, peak + 1.45])
        if middle <= left or right <= middle:
            continue
        active = float(np.quantile(activity[left:middle], 0.8))
        after = float(activity[middle:right].mean())
        priority = max(active - after, 0.0) + active * 0.4
        proposals.append((priority, peak))
    if not proposals:
        return None
    priority, peak = max(proposals)
    return {
        "start": max(start + 0.12, min(peak - 1.0, end - 2.15)),
        "end": min(end - 0.12, max(peak + 1.15, start + 2.15)),
    }, float(priority)


def _items(work: Path, corpus: dict, plan: dict) -> dict:
    metadata = {r["chunk_id"]: r for r in plan["hard_negative"] if r["split"] == "train"}
    scored = []
    for vid in sorted({r["video_id"] for r in metadata.values()}):
        data = work / FEATURE_VERSION / (vid + ".npz")
        if digest(data) != read(data.with_suffix(".json"))["data_sha256"]:
            raise ValueError("Original trace differs from its completed feature receipt")
        with np.load(data, allow_pickle=False) as cache:
            for key, evidence in metadata.items():
                if evidence["video_id"] != vid:
                    continue
                event = _event(evidence["timestamps"], cache["motion"], cache["hits"])
                if event:
                    window, priority = event
                    scored.append(
                        (
                            priority,
                            key,
                            dict(
                                corpus["items"][key],
                                selected=True,
                                historical_sample=False,
                                label_scope=DENSE_BATCH,
                                review_focus="hard_negative_dense",
                                dense_review_seconds=window,
                            ),
                        )
                    )
    return {key: row for _, key, row in sorted(scored, key=lambda r: (-r[0], r[1]))[:DENSE_LIMIT]}


def combined_labels(work: Path) -> list[dict]:
    found = jsonl(work / "openai/new_reviews.jsonl")
    for name in (DENSE_DIR, TRAJECTORY_DIR):
        stage = work / name / "new_reviews.jsonl"
        if stage.is_file():
            found.extend(jsonl(stage))
    return found


def combined_usage(work: Path) -> dict:
    primary = work / "openai"
    stage = work / DENSE_DIR
    ordinary = reviews.usage_summary(primary, batch=BATCH, cap=CAP)
    if not (stage / reviews.BINDING).is_file():
        return ordinary
    marker = read(stage / reviews.BINDING)
    ceiling = marker["cap_nusd"]
    dense = reviews.usage_summary(stage, batch=DENSE_BATCH, cap=ceiling)
    base = read_ledger(primary)
    child = read_ledger(stage)
    spent = sum(r["budget_nusd"] for r in base)
    if spent + ceiling != CAP or digest(primary / reviews.JOURNAL) != marker["parent_sha256"]:
        raise ValueError("The primary OpenAI ledger changed after assigning the remaining budget")
    adjusted = [dict(r, total_reserved_nusd=r.get("total_reserved_nusd", 0) + spent) for r in child]
    last = work / TRAJECTORY_DIR
    continuation = None
    if (last / reviews.BINDING).is_file():
        last_marker = read(last / reviews.BINDING)
        parent_cost = spent + sum(r["budget_nusd"] for r in child)
        parents = {p.name: digest(p / reviews.JOURNAL) for p in (primary, stage)}
        if (
            last_marker["prior_stage_sha256"] != parents
            or parent_cost + last_marker["cap_nusd"] != CAP
        ):
            raise ValueError("The continued review budget no longer matches its parent ledgers")
        continuation = reviews.usage_summary(
            last, batch=TRAJECTORY_BATCH, cap=last_marker["cap_nusd"]
        )
        adjusted.extend(
            dict(r, total_reserved_nusd=r.get("total_reserved_nusd", 0) + parent_cost)
            for r in read_ledger(last)
        )
    result = reviews._totals(
        base + adjusted,
        ordinary["budget_stop"]
        or dense["budget_stop"]
        or bool(continuation and continuation["budget_stop"]),
        batch=BATCH,
        cap=CAP,
    )
    result["dense_stage"] = dense
    if continuation is not None:
        result["trajectory_stage"] = continuation
    return result


def effective_status(work: Path) -> dict:
    trajectory = work / TRAJECTORY_STATUS
    if trajectory.is_file():
        return read(trajectory)
    result = work / "campaign_with_rewatch.json"
    return read(result if result.exists() else work / "campaign_status.json")


def _project(root: Path, work: Path, corpus: dict, followup: list[dict], planned: int) -> dict:
    initial = read(work / "campaign_status.json")
    dataset = root / AUGMENTED
    # Rebuild from the sealed original and both append-only projections.
    original = [
        dict(
            r,
            augmentation_roles=[],
            split=corpus["membership"][r["video_id"]],
            eligible_for_training=corpus["membership"][r["video_id"]] == "train",
        )
        for r in corpus["base"]
    ]
    plan = read(work / PLANS)
    roles = {}
    for label in ("high_potential", "hard_negative", "reference_fill"):
        for entry in plan[label]:
            roles.setdefault(entry["chunk_id"], []).append(label)
    primary = jsonl(work / "openai/new_reviews.jsonl")
    extra = []
    for row in (*primary, *followup):
        chunk = row["chunk_id"]
        side = corpus["membership"][row["video_id"]]
        route = list(roles[chunk])
        if row["review_batch"] == DENSE_BATCH:
            route.append("hard_negative_dense")
        extra.append(
            dict(row, augmentation_roles=route, split=side, eligible_for_training=side == "train")
        )
    ids = [(x["chunk_id"], x["model_tier"], x["review_batch"]) for x in (*original, *extra)]
    if len(ids) != len(set(ids)):
        raise ValueError("Replay would duplicate a teacher observation")
    save_jsonl(dataset, original + extra)
    dense_confirmed = {
        r["chunk_id"] for r in followup if FAULT_SYNONYMS & tags(r) or r["rally_type"] == "失誤"
    }
    initial.update(
        dataset_sha256=digest(dataset),
        new_rows=len(extra),
        new_windows=len({x["chunk_id"] for x in extra}),
        phase_requested=initial["phase_requested"] + planned,
        phase_completed=initial["phase_completed"] + len(followup),
        dense_rechecks={
            "planned": planned,
            "completed": len(followup),
            "new_explicit_fault_windows": len(dense_confirmed),
        },
        usage=combined_usage(work),
    )
    save(work / "campaign_with_rewatch.json", initial)
    return initial


def run(root: Path, work: Path, workers: int) -> dict:
    if (work / TRAJECTORY_STATUS).is_file():
        return effective_status(work)
    corpus = load(root)
    _, meta = matrices(corpus, work)
    initial = read(work / "campaign_status.json")
    dataset = root / AUGMENTED
    primary, stage = work / "openai", work / DENSE_DIR
    marker = stage / reviews.BINDING
    if not marker.is_file():
        if digest(dataset) != initial["dataset_sha256"]:
            raise ValueError("Primary dataset differs from its completed receipt")
        _, sizes = build_pairs(corpus, jsonl(dataset), meta)
        if sizes["fault"] >= 3:
            return {"status": "enough documented faults", "training_faults": sizes["fault"]}
    plan = read(work / PLANS)
    items = _items(work, corpus, plan)
    if not items:
        return {"status": "no real hard-negative clip has a time-localized transient"}
    stage.mkdir(exist_ok=True)
    new = stage / "new_reviews.jsonl"
    locks = (primary / ".review_driver.lock", stage / ".review_driver.lock")
    with (
        reviews.prior._exclusive_driver(locks[0], "The parent OpenAI ledger is active"),
        reviews.prior._exclusive_driver(locks[1], "The dense review ledger is active"),
    ):
        base = reviews.usage_summary(primary, batch=BATCH, cap=CAP)
        if base["active_reserved_count"] or base["budget_stop"] or base["meter_fault"]:
            raise ValueError("The primary budget does not allow a new batch")
        meta = read(primary / reviews.BINDING)
        ceiling = CAP - sum(record["budget_nusd"] for record in read_ledger(primary))
        binding = dict(
            meta,
            batch=DENSE_BATCH,
            cap_nusd=ceiling,
            parent_sha256=digest(primary / reviews.JOURNAL),
            selected_identity=reviews._sha(items),
            review_focus="hard_negative_dense",
        )
        frame_indexes = stage / "frame_indexes"
        frame_indexes.mkdir(exist_ok=True)
        for item in items.values():
            n = item["source_sha256"] + ".json"
            if not (frame_indexes / n).exists():
                (frame_indexes / n).symlink_to((root / V3 / "frame_indexes" / n).resolve())
        ledger = reviews._Ledger(
            stage,
            new,
            items,
            binding,
            credential_loader=api_key,
            credential_ref=KEY_REF,
        )
        with closing(ledger.connection):
            jobs = [
                (v, ASTRA, "hard_negative_dense", ["hard_negative_dense"], None)
                for v in items.values()
            ]
            gaps = reviews._run_stage(ledger, jobs, workers, {}, root / V3)
    rows = jsonl(new)
    status = _project(root, work, corpus, rows, len(items))
    print(
        "Dense review", status["dense_rechecks"], "gaps", dict(Counter(gaps.values())), flush=True
    )
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    result = run(args.root.resolve(), args.work.resolve(), args.workers)
    print({k: result[k] for k in ("status", "phase_completed", "phase_requested") if k in result})


if __name__ == "__main__":
    main()
