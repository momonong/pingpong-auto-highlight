"""Watch verified media, freeze disjoint cohorts, review, and publish the shared campaign."""

import argparse
import fcntl
import hashlib
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from research.tt_highlights_v1.common import ROOT, digest, now, read, save

from .features import prepare_plan
from .frames import prepare_frames
from .intake import scan
from .labeling import run_reviews, usage_summary
from .reporting import publish
from .spark_quality import verify_spark

WORK = ROOT / "data/experiments/tt-clustering-distill-v1"
DATASET = ROOT / "dataset/tt_clustering_distill_v1.jsonl"
REPORTS = ROOT / "reports"
REPORT_VERSION = digest(Path(__file__)) + ":" + digest(Path(__file__).with_name("reporting.py"))


def heartbeat(work, phase, **extra):
    status = dict(utc=now(), pid=os.getpid(), phase=phase, **extra)
    save(work / "monitor_status.json", status)
    print(status, flush=True)


def freeze(work, sources):
    signature = "\n".join(sorted(s["sha256"] for s in sources)).encode("ascii")
    wave = hashlib.sha256(signature).hexdigest()[:14]
    folder = work / "waves" / wave
    if not (folder / "plan.json").is_file():
        heartbeat(work, "local_features", wave=wave, sources=len(sources))
        plan = prepare_plan(sources, work)
        for item in plan["items"]:
            item["wave_id"] = wave
            if item["kind"] == "candidate":
                item["cluster_id"] = wave + "/" + item["cluster_id"]
        for cluster in plan["clusters"]:
            cluster["cluster_id"] = wave + "/" + cluster["cluster_id"]
        plan["wave_id"] = wave
        plan["frozen_at"] = now()
        save(folder / "plan.json", plan)
    return folder


def frames_for_all(plan, work, folder, workers):
    proof = folder / "all_frames.json"
    if proof.exists():
        return read(proof)
    rows = plan["items"]
    # Prime each original index once before decoding distinct windows in parallel.
    firsts = {row["video_id"]: row for row in rows}
    for row in firsts.values():
        prepare_frames(row, 8, work)
    missing, count = [], 0

    def extract(row):
        evidence, _ = prepare_frames(row, 8, work)
        return row["chunk_id"], evidence["actual_frames"]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, (chunk_id, actual) in enumerate(executor.map(extract, rows), 1):
            count += actual
            if actual != 8:
                missing.append({"chunk_id": chunk_id, "actual": actual})
            if i % 40 == 0:
                heartbeat(work, "extracting_8_frames", wave=folder.name, done=i, total=len(rows))
    result = dict(windows=len(rows), frames=count, shortfalls=missing, utc=now())
    save(proof, result)
    return result


def combine(plans):
    if len(plans) == 1:
        return plans[0]
    return {
        "sources": [s for plan in plans for s in plan["sources"]],
        "items": [r for plan in plans for r in plan["items"]],
        "clusters": [r for plan in plans for r in plan["clusters"]],
        "coverage": {k: sum(p["coverage"][k] for p in plans) for k in plans[0]["coverage"]},
        "seed": plans[0]["seed"],
        "sampling": {
            "candidate_sample_method": plans[0]["sampling"]["candidate_sample_method"],
            "waves": {p["wave_id"]: p["sampling"] for p in plans},
        },
    }


def cycle(args):
    work = args.work
    intake = scan(work, args.input_dir, args.remote, args.folder, args.settle, args.sync_from)
    folders = sorted((work / "waves").glob("*/plan.json"))
    known = {s["video_id"] for p in folders for s in read(p)["sources"]}
    new = [s for s in intake["sources"] if s["video_id"] not in known]
    if new:
        folders.append(freeze(work, new) / "plan.json")
    folders = sorted(folders)
    if not folders:
        heartbeat(
            work, "waiting_for_media", pending=len(intake["pending"]), errors=intake["errors"]
        )
        return
    plans = [read(p) for p in folders]
    backlog = [
        (p.parent, plan)
        for p, plan in zip(folders, plans, strict=True)
        if not (p.parent / "reviews_done.json").is_file()
    ]
    for folder, plan in backlog:
        heartbeat(work, "checking_clusters", wave=folder.name)
        quality = verify_spark(plan, work)
        save(folder / "spark.json", quality)
        frames_for_all(plan, work, folder, args.frame_workers)
        heartbeat(
            work,
            "openai_api",
            wave=folder.name,
            planned_sol=sum(r["selected"] for r in plan["items"]),
        )
        result = run_reviews(plan, work, args.dataset, workers=args.api_workers)
        save(folder / "review_outcome.json", result)
        # A missing local input or a transient pre-dispatch error may be retried safely.
        # Uncertain billed attempts stay reserved in the ledger across any retry.
        if not result["gaps"] or result["usage"]["budget_stop"]:
            save(folder / "reviews_done.json", result)
    usage = usage_summary(work)
    signature = {
        "plans": {p.parent.name: digest(p) for p in folders},
        "report_generator": REPORT_VERSION,
        "dataset": digest(args.dataset) if args.dataset.is_file() else None,
        "usage": usage,
    }
    published = work / "published.json"
    if not published.is_file() or read(published)["signature"] != signature:
        heartbeat(work, "publishing", waves=len(plans))
        aggregate = combine(plans)
        aggregate["local_quality"] = []
        for path in folders:
            quality = read(path.parent / "spark.json")
            frames = read(path.parent / "all_frames.json")
            aggregate["local_quality"].append(
                {
                    "wave": path.parent.name,
                    "spark_status": quality["status"],
                    "silhouette": quality.get("silhouette_score"),
                    "evaluated": quality.get("evaluated_count", 0),
                    "jpeg_frames": frames["frames"],
                    "windows": frames["windows"],
                    "frame_shortfall_count": len(frames["shortfalls"]),
                }
            )
        result = publish(aggregate, args.dataset, usage, args.reports, work)
        if result["render"]["status"] == "failed":
            raise RuntimeError(result["render"]["error"])
        save(
            args.reports / "cluster_usage.json",
            {
                **usage,
                "utc": now(),
                "endpoint": "https://api.openai.com/v1/responses",
                "currency": "USD",
                "source": "OpenAI response usage at Standard rates",
                "price_source": "https://developers.openai.com/api/docs/pricing",
                "balance_scope": "shared experiment budget",
            },
        )
        save(published, dict(utc=now(), signature=signature, result=result))
    heartbeat(
        work,
        "watching" if args.watch else "finished_scan",
        sources=sum(len(p["sources"]) for p in plans),
        waves=len(plans),
        spend=usage["spent_usd"],
        held=usage["held_usd"],
        pending=len(intake["pending"]),
        errors=intake["errors"],
        interval=args.interval,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config", type=Path, help="JSON file with input_dirs and optional remote/folder"
    )
    ap.add_argument("--input-dir", type=Path, action="append", default=[])
    ap.add_argument("--remote")
    ap.add_argument("--folder")
    ap.add_argument("--sync-from", type=Path, action="append", default=[])
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--reports", type=Path, default=REPORTS)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--settle", type=int, default=30)
    ap.add_argument("--api-workers", type=int, default=6)
    ap.add_argument("--frame-workers", type=int, default=4)
    args = ap.parse_args()
    if args.config:
        if args.input_dir or args.remote or args.folder or args.sync_from:
            ap.error("Choose --config or explicit source options.")
        config = read(args.config)
        if not isinstance(config.get("input_dirs"), list):
            ap.error("The source config needs an input_dirs list.")
        args.input_dir = [Path(path) for path in config["input_dirs"]]
        args.remote = config.get("remote")
        args.folder = config.get("folder")
        args.sync_from = [Path(path) for path in config.get("sync_from", [])]
    if not args.input_dir:
        ap.error("At least one local sync directory is required.")
    if (
        bool(args.remote) != bool(args.folder)
        or min(args.interval, args.settle, args.frame_workers, args.api_workers) < 1
    ):
        ap.error(
            "Set both --remote and --folder for Drive. Use positive intervals and worker counts."
        )
    os.umask(0o077)
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / ".monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                cycle(args)
            except Exception as error:
                heartbeat(args.work, "interrupted", reason=f"{type(error).__name__}: {error}"[:800])
                traceback.print_exc(file=sys.stderr)
                if not args.watch:
                    raise
            if not args.watch:
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
