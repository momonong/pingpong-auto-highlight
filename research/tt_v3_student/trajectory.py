"""Verify short point-ending faults using high-resolution frames of the original video."""

import argparse
import copy
import os
import re
from contextlib import ExitStack, closing
from itertools import pairwise
from pathlib import Path

from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save
from research.tt_v3_student.campaign import AUGMENTED, CAP, KEY_REF, PLANS, api_key, read_ledger
from research.tt_v3_student.corpus import ASTRA, V3, jsonl, load, save_jsonl
from research.tt_v3_student.rewatch import (
    DENSE_DIR,
    TRAJECTORY_DIR,
    TRAJECTORY_STATUS,
    combined_usage,
)
from research.tt_v3_student.rewatch import TRAJECTORY_BATCH as BATCH

V2 = Path("dataset/tt_highlights_v2.jsonl")
SWING = re.compile("揮拍|伸拍|擊球|發球|迎球|低位追球")
END = re.compile("停止|收拍|收勢|垂拍|站直|離桌|離開|彎腰|撿球|走開|放低")
BALL = re.compile("白球|白色拖影|疑似球|可見球|落球處")


def _settings(item: dict, anchor: float, hint: dict) -> dict:
    start, end = item["timestamps"]["start"], item["timestamps"]["end"]
    left = max(start + 0.08, min(anchor - 0.79, end - 1.62))
    right = min(end - 0.08, max(anchor + 0.74, start + 1.62))
    return dict(
        item,
        selected=True,
        historical_sample=False,
        label_scope=BATCH,
        review_focus=reviews.TRAJECTORY_FOCUS,
        review_pixels=1024,
        review_frame_count=24,
        dense_review_seconds={"start": round(left, 7), "end": round(right, 7)},
        trajectory_hint=hint,
    )


def _legacy_clips(root: Path, corpus: dict) -> list[dict]:
    videos = {Path(s["video_path"]).stem: s["video_id"] for s in corpus["sources"].values()}
    found = []
    for label in jsonl(root / V2):
        vid = videos.get(label["video_id"])
        if corpus["membership"].get(vid) != "train" or label.get("rally_type") != "失誤":
            continue
        times = [event["source_sec"] for event in label["evidence_events"]]
        ball = [
            event["source_sec"]
            for event in label["evidence_events"]
            if BALL.search(event["observation"])
        ]
        if not ball or len(times) < 2:
            continue
        around = ball[0]
        possible = [
            r
            for r in corpus["items"].values()
            if r["video_id"] == vid
            and r["kind"] == "candidate"
            and r["timestamps"]["start"] <= min(times)
            and r["timestamps"]["end"] >= max(times)
        ]
        if not possible:
            continue
        item = min(
            possible,
            key=lambda r: abs(r["timestamps"]["start"] - label["timestamps"]["start"]),
        )
        found.append(
            _settings(
                item,
                around,
                {
                    "source": "prior_v2_ball_location",
                    "prior_clip": label["chunk_id"],
                    "prior_evidence_times": times,
                    "prior_anchor_sec": around,
                },
            )
        )
    return found


def _current_clips(work: Path, corpus: dict) -> list[dict]:
    draw = read(work / PLANS)["hard_negative"]
    scope = {entry["chunk_id"] for entry in draw if entry["split"] == "train"}
    cases = {}
    for directory in ("openai", DENSE_DIR):
        for label in jsonl(work / directory / "new_reviews.jsonl"):
            key = label["chunk_id"]
            if key not in scope or not label["is_rally"] or label["highlight_score"] > 5.5:
                continue
            events = label["evidence_events"]
            for first, last in pairwise(events):
                interval = last["source_sec"] - first["source_sec"]
                if (
                    not 0.10 <= interval <= 2.0
                    or not SWING.search(first["observation"])
                    or not END.search(last["observation"])
                ):
                    continue
                ranking = (
                    "occlusion" in label["tags"] or "foreground_occlusion" in label["tags"],
                    label["model_tier"] != ASTRA,
                    interval,
                )
                anchor = first["source_sec"] + min(interval * 0.45, 0.55)
                case = _settings(
                    corpus["items"][key],
                    anchor,
                    {
                        "source": "frozen_hard_negative_short_play",
                        "prior_response_id": label["response_id"],
                        "prior_evidence_times": [first["source_sec"], last["source_sec"]],
                        "prior_anchor_sec": anchor,
                    },
                )
                if key not in cases or ranking < cases[key][0]:
                    cases[key] = (ranking, case)
    ordered = sorted(cases.values(), key=lambda entry: (entry[0], entry[1]["chunk_id"]))
    return [item for _, item in ordered[:4]]


def plan(root: Path, work: Path, corpus: dict, stage: Path) -> dict:
    path = stage / "trajectory_plan.json"
    source = {
        "cohort": digest(root / V3 / "plan.json"),
        "v2_labels": digest(root / V2),
        "directed_draw": digest(work / PLANS),
        "primary_labels": digest(work / "openai/new_reviews.jsonl"),
        "dense_labels": digest(work / DENSE_DIR / "new_reviews.jsonl"),
    }
    if path.is_file():
        frozen = read(path)
        if frozen["source_sha256"] != source:
            raise ValueError("The frozen trajectory shortlist sources changed")
        return frozen
    items = _legacy_clips(root, corpus) + _current_clips(work, corpus)
    frozen = {"source_sha256": source, "items": {item["chunk_id"]: item for item in items}}
    if len(frozen["items"]) != len(items) or not 1 <= len(items) <= 7:
        raise ValueError("The targeted trajectory cohort is invalid")
    save(path, frozen)
    return frozen


def _frames(root: Path, stage: Path, items: dict) -> list[dict]:
    frame_indexes = stage / "frame_indexes"
    frame_indexes.mkdir(exist_ok=True)
    result = []
    for item in items.values():
        filename = item["source_sha256"] + ".json"
        if not (frame_indexes / filename).exists():
            (frame_indexes / filename).symlink_to(
                (root / V3 / "frame_indexes" / filename).resolve()
            )
        _, proof = reviews._frame_inputs(item, ASTRA, stage)
        inside = proof["frame_source_sec"][1:-1]
        if max(b - a for a, b in pairwise(inside)) > 0.16:
            raise ValueError("High temporal resolution was not achieved")
        result.append(
            {
                "chunk_id": item["chunk_id"],
                "source": item["trajectory_hint"]["source"],
                "dense_start_sec": inside[0],
                "dense_end_sec": inside[-1],
                "actual_frames": proof["actual_frames"],
                "pixels": proof["review_pixels"],
                "manifest": proof["manifest"],
            }
        )
    return result


def _snapshot(root: Path, work: Path) -> Path:
    import shutil

    base = work / "before-trajectory"
    base.mkdir(exist_ok=True)
    previous = read(work / "campaign_with_rewatch.json")
    snapshot = base / "dataset.jsonl"
    if not snapshot.is_file():
        if digest(root / AUGMENTED) != previous["dataset_sha256"]:
            raise ValueError("The previous augmented dataset no longer matches its receipt")
        shutil.copyfile(root / AUGMENTED, snapshot)
    if digest(snapshot) != previous["dataset_sha256"]:
        raise ValueError("Archived augmented dataset no longer matches its receipt")
    items = {
        "ranker.npz": work / "models/v3_ranker.npz",
        "rank_metrics.json": work / "rank_metrics.json",
        "rank_predictions.jsonl": work / "rank_predictions.jsonl",
        "rank_pairs.jsonl": work / "rank_pairs.jsonl",
        "delivery_audit.json": work / "delivery_audit.json",
    }
    for key in ("report.md", "report.json", "usage.json", "sha256.json", "spot_checks.md"):
        items[key] = root / "reports" / ("model_benchmark_" + key)
    for name, src in items.items():
        if src.is_file() and not (base / name).exists():
            shutil.copyfile(src, base / name)
    return snapshot


def project(root: Path, work: Path, corpus: dict, stage: Path, gap: dict, planned: int) -> dict:
    previous = read(work / "campaign_with_rewatch.json")
    archived = _snapshot(root, work)
    base = jsonl(archived)
    new = jsonl(stage / "new_reviews.jsonl")
    # Both the V3 and V2 hint match were kept entirely on training recordings.
    if any(corpus["membership"][row["video_id"]] != "train" for row in new):
        raise ValueError("Trajectory follow-up crossed the sealed training split")
    additions = [
        dict(
            row,
            augmentation_roles=["hard_negative", "hard_negative_trajectory"],
            split="train",
            eligible_for_training=True,
        )
        for row in new
    ]
    ids = [(r["chunk_id"], r["model_tier"], r["review_batch"]) for r in base + additions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate teacher observations on resume")
    save_jsonl(root / AUGMENTED, base + additions)
    findings = [
        {
            "chunk_id": r["chunk_id"],
            "evidence": r["fault_evidence"],
            "score": r["highlight_score"],
            "visible_strokes": r["visible_strokes"],
        }
        for r in additions
        if r["fault_evidence"]["kind"] is not None
    ]
    previous.update(
        dataset_sha256=digest(root / AUGMENTED),
        new_rows=previous["new_rows"] + len(additions),
        new_windows=len({r["chunk_id"] for r in base + additions if r["augmentation_roles"]}),
        phase_requested=previous["phase_requested"] + planned,
        phase_completed=previous["phase_completed"] + len(additions),
        trajectory_rechecks={
            "planned": planned,
            "completed": len(additions),
            "confirmed": findings,
            "gaps": {k[0]: v for k, v in gap.items()},
        },
        usage=combined_usage(work),
    )
    save(work / TRAJECTORY_STATUS, previous)
    return previous


def run(root: Path, work: Path, *, dry_run=False) -> dict:
    corpus = load(root)
    stage = work / TRAJECTORY_DIR
    stage.mkdir(exist_ok=True)
    parent = (work / "openai", work / DENSE_DIR)
    with ExitStack() as stack:
        for p in (*parent, stage):
            stack.enter_context(
                reviews.prior._exclusive_driver(p / ".review_driver.lock", "Review ledger active")
            )
        frozen = plan(root, work, corpus, stage)
        items = frozen["items"]
        frames = _frames(root, stage, items)
        save(stage / "input_evidence.json", frames)
        if dry_run:
            return {"frames": frames}
        balances = combined_usage(work)
        parent_records = [r for folder in parent for r in read_ledger(folder)]
        parent_active = any(r["status"] in {"reserved", "sent"} for r in parent_records)
        starting = not (stage / reviews.BINDING).is_file()
        if parent_active or balances["meter_fault"] or (starting and balances["budget_stop"]):
            raise ValueError("An unsettled or stopped budget cannot authorize any new batch")
        reserved = sum(r["budget_nusd"] for r in parent_records)
        binding = dict(
            copy.deepcopy(read(parent[0] / reviews.BINDING)),
            batch=BATCH,
            cap_nusd=CAP - reserved,
            prior_stage_sha256={p.name: digest(p / reviews.JOURNAL) for p in parent},
            selected_identity=reviews._sha(items),
            frame_counts={ASTRA: 24},
            review_focus=reviews.TRAJECTORY_FOCUS,
        )
        ledger = reviews._Ledger(
            stage,
            stage / "new_reviews.jsonl",
            items,
            binding,
            credential_loader=api_key,
            credential_ref=KEY_REF,
        )
        with closing(ledger.connection):
            jobs = [(item, ASTRA, BATCH, [BATCH], None) for item in items.values()]
            gaps = reviews._run_stage(ledger, jobs, 3, {}, root / V3)
        return project(root, work, corpus, stage, gaps, len(items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    status = run(args.root.resolve(), args.work.resolve(), dry_run=args.dry_run)
    print(status["frames"] if args.dry_run else status["trajectory_rechecks"], flush=True)


if __name__ == "__main__":
    main()
