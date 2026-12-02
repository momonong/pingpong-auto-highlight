"""Freeze and assess an independent five-date benchmark from original frames."""

import argparse
import math
import os
from collections import Counter, defaultdict
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v5 import corpus
from research.tt_scene_v5_1 import reviews
from research.tt_v3_student.corpus import jsonl, save_jsonl

WORK = reviews.WORK
RAW = WORK / "golden_observations.jsonl"
DATA = Path("benchmarks/golden_eval_100_cot.jsonl")
QUOTAS = {"elite_match": 20, "ordinary_match": 30, "warm_up_drill": 30, "idle": 20}
POOL = {"warm_up_drill": 83, "elite_match": 35, "ordinary_match": 44, "idle": 31}


def _mid(item):
    start, end = reviews.bounds(item)
    return (start + end) * 0.5


def _prior(root):
    path = root / "dataset/tt_distill_v3_augmented.jsonl"

    def order(row):
        return "astra" in row["model_tier"], row["confidence"]

    by_window = {}
    for row in jsonl(path):
        key = row["chunk_id"]
        if key not in by_window or order(row) > order(by_window[key]):
            by_window[key] = row
    return by_window


def plan(root):
    parent = root / corpus.WORK
    work = root / WORK
    source_files = {
        "sources": parent / "source_manifest.json",
        "reference": parent / "merged_reference.jsonl",
        "previous_reviews": root / "dataset/tt_distill_v3_augmented.jsonl",
        "augmentation": work / "augmentation_plan.json",
        "signals": parent / "window_signals.json",
        "candidates": parent / "candidate_windows.json",
    }
    proof = {key: digest(path) for key, path in source_files.items()}
    filename = work / "golden_plan.json"
    if filename.is_file():
        existing = read(filename)
        if existing["input_sha256"] != proof or existing["rubric"] != reviews.VERSION:
            raise ValueError("Frozen golden reference sources changed")
        return existing

    manifest = corpus.source_manifest(root)
    sources = manifest["sources"]
    reference = jsonl(source_files["reference"])
    augment = read(source_files["augmentation"])["items"]
    by_source = defaultdict(list)
    for item in reference:
        by_source[item["video_id"]].append(item)
    for item in augment:
        # Training may consume the label's context frames as well as the target.
        for view in item["views"].values():
            by_source[item["video_id"]].append(item | {"timestamps": view["timestamps"]})
    drill_times = {
        video: [_mid(r) for r in rows if r.get("scene_type") == "warm_up_drill"]
        for video, rows in by_source.items()
    }
    signals = read(source_files["signals"])
    prior = _prior(root)
    queues = {role: defaultdict(list) for role in POOL}
    for key, item in read(source_files["candidates"]).items():
        video = item["video_id"]
        related = by_source[video]
        if any(reviews.overlaps(item, row, 4.0) for row in related):
            continue
        s = signals[key]
        before = prior.get(key, {})
        original_score = before.get("highlight_score", 4.5)
        reason = before.get("brief_reason", "")
        motion = float(s["opposition"]) + max(0, s["motion_contrast"])
        steady = s["context_density"] + 0.10 * s["burst"] - 3.5 * (s["rhythm_variance"] or 0)
        center = _mid(item)
        nearest = min((abs(center - sec) for sec in drill_times.get(video, [])), default=5000)
        persistent = any(word in reason for word in ("練球", "熱身", "餵球", "規律對拉"))
        guard = item["kind"] == "control"
        active = s["impact_count"] >= 2
        scores = {
            "elite_match": 0.72 * original_score + 1.5 * motion + 0.15 * s["burst"],
            "ordinary_match": 1.7 * motion
            - abs(original_score - 5.8) / 3
            + 0.15 * min(s["burst"], 6),
            "warm_up_drill": 2.3 * persistent
            + 2.3 * math.exp(-nearest / 45)
            + 1.8 * math.exp(-center / 140)
            + steady
            + 0.25 * motion,
            "idle": 2.5 * guard
            + 0.6 * (before.get("is_rally") is False)
            - 0.22 * s["impact_count"]
            - motion
            + 0.08 * s["pause"],
        }
        if not active or guard:
            scores.pop("elite_match")
            scores.pop("ordinary_match")
            scores.pop("warm_up_drill")
        if active and not guard and before.get("is_rally") is not False:
            scores.pop("idle")
        for role, quality in scores.items():
            queues[role][item["session_id"]].append((quality, item))
    for group in queues.values():
        for rows in group.values():
            rows.sort(key=lambda row: (row[0], row[1]["chunk_id"]))

    chosen = []
    identified = set()
    per_role = Counter()
    per_date = Counter()
    while True:
        before = len(chosen)
        for role, target in POOL.items():
            if per_role[role] >= target:
                continue
            by_day = queues[role]
            options = []
            for day, queue in by_day.items():
                while queue and (
                    queue[-1][1]["chunk_id"] in identified
                    or any(reviews.overlaps(queue[-1][1], old, 0.65) for old in chosen)
                ):
                    queue.pop()
                if queue:
                    quality, row = queue[-1]
                    options.append((quality - 0.16 * per_date[role, day], day, row))
            if not options:
                continue
            _, day, item = max(options, key=lambda row: (row[0], row[1]))
            by_day[day].pop()
            key = item["chunk_id"]
            s = signals[key]
            spec = {reviews.ASTRA: (19, 768, 3.0) if role == "elite_match" else (15, 640, 4.0)}
            duration = sources[item["video_id"]]["duration"]
            row = reviews.item_view(
                item, duration, s, spec, reason="independent_golden_review", split="golden_eval"
            )
            chosen.append(row | {"candidate_slice": role})
            identified.add(key)
            per_role[role] += 1
            per_date[role, day] += 1
        if before == len(chosen):
            break
    if len({r["session_id"] for r in chosen}) != 5 or len(chosen) < sum(QUOTAS.values()):
        raise ValueError("Independent golden plan lacks enough original windows or dates")
    frozen = dict(
        batch=reviews.GOLDEN,
        cap_nusd=reviews.GOLDEN_CAP,
        rubric=reviews.VERSION,
        input_sha256=proof,
        quotas=QUOTAS,
        pool=dict(per_role),
        items=chosen,
    )
    save(filename, frozen)
    return frozen


def bucket(row):
    if row["contextual_only"] or row["confidence"] < 0.76:
        return None
    scene = row["scene_type"]
    if scene != "match_play":
        return scene if scene in QUOTAS else None
    if row["tactical_rally"] and (row["visible_strokes"] or 0) >= 4:
        return "elite_match"
    return "ordinary_match"


def draw(jobs, ledger):
    pending = {job[0]["chunk_id"]: job for job in jobs}
    while pending and not (ledger.budget_stopped or ledger.provider_stop or ledger.fatal):
        tally = Counter()
        for record in ledger.records.values():
            if record["status"] == "completed":
                tally[bucket(record["label"])] += 1
            if not ledger.pending((record["chunk_id"], record["model"])):
                pending.pop(record["chunk_id"], None)
        asking = {
            role: count - tally[role] for role, count in QUOTAS.items() if count > tally[role]
        }
        if not asking:
            break
        priority = sorted(asking, key=lambda role: -asking[role] / QUOTAS[role])
        next_batch = []
        for role in priority:
            matching = [job for job in pending.values() if job[0]["candidate_slice"] == role]
            take = min(16, max(4, math.ceil(asking[role] * 0.85)))
            for job in matching[:take]:
                next_batch.append(pending.pop(job[0]["chunk_id"]))
        if not next_batch:
            break
        yield next_batch


def context_rows(root):
    path = root / reviews.GOLDEN_CONTEXT_DATA
    if not path.is_file():
        return []
    batch = reviews.GOLDEN_CONTEXT
    locked = read(root / WORK / f"{batch}_plan.json")
    groups = {
        item["chunk_id"]: {row["chunk_id"]: row for row in item["windows"]}
        for item in locked["items"]
    }
    result = []
    for group in reviews.stage_rows(root, batch, path):
        items = groups[group["chunk_id"]]
        for row in group["windows"]:
            original = items[row["chunk_id"]]
            if (
                row["review_batch"] != batch
                or row["model_tier"] != reviews.ASTRA
                or row["split"] != "golden_eval"
                or row["response_id"] != group["response_id"]
                or any(
                    row[name] != original[name]
                    for name in ("video_id", "session_id", "source_sha256", "timestamps")
                )
                or row["review_window"] != original["timestamps"]
                or Path(row["sheet"]).name != row["sheet"]
                or digest(root / WORK / batch / row["sheet"]) != row["sheet_sha256"]
            ):
                raise ValueError("Context review differs from its frozen source evidence")
            result.append(row)
    return result


def finalize(root):
    raw = reviews.stage_rows(root, reviews.GOLDEN, root / RAW)
    entries = defaultdict(list)
    for row in raw:
        usable = bucket(row)
        if usable is not None:
            entries[usable].append(row)
    selected = []
    used_by_date = Counter()
    for role, target in QUOTAS.items():
        ordered = sorted(
            entries[role],
            key=lambda row: (
                -(row["highlight_score"] or 0) if role == "elite_match" else 0,
                -(row["visible_strokes"] or 0) if role == "elite_match" else 0,
                -row["confidence"],
                row["chunk_id"],
            ),
        )
        for _ in range(min(target, len(ordered))):
            row = (
                ordered[0]
                if role == "elite_match"
                else min(ordered, key=lambda value: used_by_date[value["session_id"]])
            )
            ordered.remove(row)
            used_by_date[row["session_id"]] += 1
            selected.append(
                dict(row, benchmark_group=role, benchmark_id=f"TTG{len(selected) + 1:03d}")
            )
    supplemental = root / reviews.GOLDEN_SUPPLEMENT_DATA
    if supplemental.is_file():
        batch = reviews.GOLDEN_SUPPLEMENT
        frozen = read(root / WORK / f"{batch}_plan.json")
        items = {row["chunk_id"]: row for row in frozen["items"]}
        new = reviews.stage_rows(root, batch, supplemental)
        for row in sorted(new, key=lambda value: (-value["confidence"], value["chunk_id"])):
            item = items[row["chunk_id"]]
            if (
                row["review_batch"] != batch
                or row["model_tier"] != reviews.ASTRA
                or row["split"] != "golden_eval"
                or any(
                    row[name] != item[name]
                    for name in ("video_id", "session_id", "source_sha256", "timestamps")
                )
                or row["review_window"] != item["views"][reviews.ASTRA]["timestamps"]
                or any(reviews.overlaps(row, original) for original in raw)
            ):
                raise ValueError("Supplementary golden observation differs from its frozen source")
            role = bucket(row)
            if role is None:
                continue
            entries[role].append(row)
            if sum(value["benchmark_group"] == role for value in selected) >= QUOTAS[role]:
                continue
            used_by_date[row["session_id"]] += 1
            selected.append(
                dict(row, benchmark_group=role, benchmark_id=f"TTG{len(selected) + 1:03d}")
            )
        raw += new
    contextual = context_rows(root)
    for row in sorted(
        contextual,
        key=lambda value: (
            -(value["highlight_score"] or 0),
            -value["confidence"],
            value["chunk_id"],
        ),
    ):
        role = bucket(row)
        if role is None:
            continue
        entries[role].append(row)
        if sum(value["benchmark_group"] == role for value in selected) >= QUOTAS[role]:
            continue
        if any(reviews.overlaps(row, original) for original in selected):
            raise ValueError("Context review duplicates a selected benchmark window")
        used_by_date[row["session_id"]] += 1
        selected.append(dict(row, benchmark_group=role, benchmark_id=f"TTG{len(selected) + 1:03d}"))
    raw += contextual
    dataset = root / DATA
    save_jsonl(dataset, selected)
    counts = Counter(row["benchmark_group"] for row in selected)
    receipt = dict(
        path=str(DATA),
        dataset_sha256=digest(dataset),
        model=reviews.ASTRA,
        counts=dict(counts),
        expected=QUOTAS,
        by_date=dict(used_by_date),
        total_observations=len(raw),
        observed_counts={role: len(rows) for role, rows in entries.items()},
        complete=dict(counts) == QUOTAS and len(used_by_date) == 5,
        independence="Original target and review intervals disjoint from V5/V5.1 label windows.",
        elite_rule="Top Astra scores among tactical rallies with four or more observed strokes.",
        assessment="Independent Astra-observed events on source PTS, human review pending.",
    )
    save(root / WORK / "golden_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "review", "finalize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    with (root / WORK / "golden.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        frozen = plan(root)
        print(frozen["pool"], flush=True)
        if args.phase == "review":
            reviews.run(root, frozen, RAW, args.workers, draw=draw)
        if args.phase != "plan":
            print(finalize(root), flush=True)


if __name__ == "__main__":
    main()
