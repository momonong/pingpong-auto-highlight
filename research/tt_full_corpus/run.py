"""One closed cohort, one independent US$70 budget, one restartable local service."""

import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path

from research.tt_highlights_v1.common import ROOT, digest, now, read, save

from .intake import admit, freeze, validate_cohort

WORK = ROOT / "data/experiments/tt-full-corpus-v3"
PREVIOUS = ROOT / "data/experiments/tt-clustering-distill-v1"
LABELS = ROOT / "dataset/tt_distill_v1.jsonl"
HISTORICAL = ROOT / "dataset/tt_clustering_distill_v1.jsonl"
REPORTS = ROOT / "reports"


def heartbeat(work, phase, **fields):
    status = dict(utc=now(), phase=phase, **fields)
    save(work / "status.json", status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


def link_cache(source, target):
    if not source.is_file() or target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def import_unchanged_frames(plan, work, previous):
    """Share completed, content-addressed artifacts only; new receipts stay in this batch."""
    for source in plan["sources"]:
        name = Path("frame_indexes") / (source["sha256"] + ".json")
        link_cache(previous / name, work / name)
    for item in plan["items"]:
        if item["kind"] != "candidate":
            continue
        for n in (8, 12):
            group = Path("frames") / item["chunk_id"] / str(n)
            receipt = previous / group / "frames.json"
            if not receipt.exists():
                continue
            evidence = read(receipt)
            if (
                evidence["source_sha256"] != item["source_sha256"]
                or evidence["interval_seconds"] != item["timestamps"]
                or evidence["actual_frames"] != n
            ):
                continue
            files = [f"{i:02d}.jpg" for i in range(1, n + 1)]
            if all((previous / group / name).is_file() for name in files):
                for name in [*files, "frames.json"]:
                    link_cache(previous / group / name, work / group / name)


def inspect_plan(plan, sources):
    source_ids = {s["video_id"] for s in sources}
    if {s["video_id"] for s in plan["sources"]} != source_ids:
        raise ValueError("Plan omitted or added an original.")
    if len({i["chunk_id"] for i in plan["items"]}) != len(plan["items"]):
        raise ValueError("Duplicate chunk_id in frozen plan.")
    for vid in source_ids:
        group = [i for i in plan["items"] if i["video_id"] == vid]
        controls = [c for c in group if c["kind"] == "control"]
        if not 20 <= len(controls) <= 30 or not all(c["selected"] for c in controls):
            raise ValueError("Every original needs 20 to 30 full-film blind points.")
        if any(
            not 4.999 <= c["timestamps"]["end"] - c["timestamps"]["start"] <= 15.001
            for c in group
            if c["kind"] == "candidate"
        ):
            raise ValueError("Unexpected candidate duration.")


def verify_sources(plan):
    for s in plan["sources"]:
        current = Path(s["video_path"]).stat()
        if (current.st_size, current.st_mtime_ns) != (s["size"], s["mtime_ns"]):
            raise ValueError("A frozen source changed. Restore the matching recording first.")


def retryable_preflight(gaps):
    # These failures all happened before a generation request. A billed or
    # uncertain receipt remains terminal and is never the reason for a retry.
    codes = {
        "preflight_ConnectTimeout",
        "preflight_ReadTimeout",
        "preflight_ConnectionError",
        "preflight_http_429",
        "preflight_http_500",
        "preflight_http_502",
        "preflight_http_503",
        "preflight_http_504",
    }
    return any(g.get("status") in codes or g.get("resume_gap") in codes for g in gaps)


def process(gate, sources, work, previous, workers, api_workers):
    from research.tt_cluster_distill.run import frames_for_all
    from research.tt_cluster_distill.spark_quality import verify_spark

    from .planning import prepare_corpus
    from .reporting import publish
    from .reviews import EXPANSION, run_reviews
    from .splits import partition, training_files

    frozen = work / "plan.json"
    if not frozen.exists():
        heartbeat(work, "calibrating", originals=len(sources))
        history = [json.loads(line) for line in HISTORICAL.read_text().splitlines()]
        plan = prepare_corpus(sources, work, previous, history)
        inspect_plan(plan, sources)
        plan["cohort_identity"] = gate["cohort_identity"]
        plan["previous_dataset_sha256"] = digest(HISTORICAL)
        plan["frozen_at"] = now()
        save(frozen, plan)
    plan = read(frozen)
    inspect_plan(plan, sources)
    if (
        plan["cohort_identity"] != gate["cohort_identity"]
        or digest(HISTORICAL) != plan["previous_dataset_sha256"]
    ):
        raise ValueError("Frozen batch or comparison provenance changed.")
    verify_sources(plan)
    save(work / "session_partition.json", partition(plan))
    heartbeat(work, "verifying_spark", windows=len(plan["items"]))
    spark = verify_spark(plan, work)
    if spark["status"] != "verified":
        raise ValueError("The requested full-corpus cluster comparison is unavailable.")
    save(work / "spark.json", spark)
    heartbeat(work, "extracting_frames", windows=len(plan["items"]))
    import_unchanged_frames(plan, work, previous)
    frames = frames_for_all(plan, work, work, workers)
    if frames["shortfalls"] or frames["frames"] != 8 * len(plan["items"]):
        raise ValueError("The frozen corpus is missing eight-frame evidence.")
    verify_sources(plan)
    expansion_path = work / EXPANSION
    expansion = read(expansion_path) if expansion_path.is_file() else None
    extra = len(expansion["chunk_ids"]) if expansion else 0
    heartbeat(
        work,
        "openai_api",
        budget_usd=70,
        selected=sum(i["selected"] for i in plan["items"]) + extra,
        priority_expansion=extra,
    )
    result = run_reviews(plan, work, previous, LABELS, workers=api_workers)
    save(work / "review_outcome.json", result)
    usage = result["usage"]
    if not (0 <= usage["spent_usd"] <= usage["spent_usd"] + usage["held_usd"] <= 70.000000001):
        raise ValueError("Review receipts do not reconcile within the batch budget.")
    save(
        REPORTS / "full_corpus_usage.json",
        dict(
            usage,
            price_source="https://developers.openai.com/api/docs/pricing",
            billing_source="OpenAI Responses API standard rates and provider-reported tokens",
            account_balance_usd=None,
            utc=now(),
        ),
    )
    heartbeat(work, "publishing", spend_usd=usage["spent_usd"], held_usd=usage["held_usd"])
    plan["local_quality"] = {
        "gpu": spark["gpu"]["name"],
        "silhouette": spark["silhouette_score"],
        "normalization": "full-corpus pooled feature geometry",
        "evaluated": spark["evaluated_count"],
        "n_frames": frames["frames"],
    }
    if expansion:
        plan["priority_expansion"] = expansion
    report = publish(plan, LABELS, usage, REPORTS, work)
    try:
        split = training_files(plan, LABELS, work)
    except ValueError as error:
        if "no labeled windows" not in str(error) or not (result["gaps"] or usage["budget_stop"]):
            raise
        split = {"shortfall": str(error)}
    held = usage["held_usd"]
    gaps = result["gaps"]
    phase = "finished"
    if usage["budget_stop"]:
        phase = "budget_stopped"
    elif held:
        phase = "needs_reconciliation"
    elif retryable_preflight(gaps):
        phase = "retry_preflight"
    elif gaps:
        phase = "review_gaps"
    save(
        work / "completion.json",
        dict(
            utc=now(),
            phase=phase,
            cohort_identity=gate["cohort_identity"],
            plan_sha256=digest(frozen),
            priority_expansion_sha256=digest(expansion_path) if expansion else None,
            dataset_sha256=digest(LABELS),
            sources=len(plan["sources"]),
            frame_evidence=frames,
            usage=usage,
            split=split,
            report=report,
            gaps=gaps,
        ),
    )
    heartbeat(
        work,
        phase,
        sources=len(sources),
        spend_usd=usage["spent_usd"],
        held_usd=held,
        gaps=len(gaps),
    )
    return phase


def main():
    from .reviews import EXPANSION, prepare_priority_expansion, usage_summary

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["freeze", "check", "watch", "once", "prepare-priority"])
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--previous", type=Path, default=PREVIOUS)
    ap.add_argument(
        "--count", type=int, default=None, help="User-confirmed number of new Drive originals."
    )
    ap.add_argument("--settle", type=int, default=30)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--frame-workers", type=int, default=4)
    ap.add_argument("--api-workers", type=int, default=4)
    args = ap.parse_args()
    if min(args.settle, args.interval, args.frame_workers, args.api_workers) < 1:
        ap.error("Worker counts, intervals and settle times must be positive.")
    os.umask(0o077)
    work, previous = args.work.resolve(), args.previous.resolve()
    work.mkdir(parents=True, exist_ok=True)
    config = read(previous / "monitor_config.json")
    with (work / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "freeze":
            if args.count is None:
                ap.error("freeze requires --count")
            cohort = freeze(work, previous, config["remote"], config["folder"], args.count)
            print(
                f"Frozen {len(cohort['new'])} new originals and "
                f"{len(cohort['previously_processed'])} historical originals."
            )
            return
        cohort = read(work / "cohort.json")
        validate_cohort(cohort)
        if args.command == "prepare-priority":
            plan = read(work / "plan.json")
            if plan["cohort_identity"] != cohort["identity"]:
                raise ValueError("Priority selection is for a different cohort")
            expansion = prepare_priority_expansion(plan, work, LABELS)
            print(f"Frozen {len(expansion['chunk_ids'])} additional candidate windows.", flush=True)
            return
        completed = work / "completion.json"
        if completed.exists() and args.command != "check":
            prior = read(completed)
            expansion_path = work / EXPANSION
            marker = digest(expansion_path) if expansion_path.is_file() else None
            if (
                prior.get("priority_expansion_sha256")
                and prior["priority_expansion_sha256"] != marker
            ):
                raise ValueError("Completed priority expansion lost its frozen selection")
            pending_expansion = marker and prior.get("priority_expansion_sha256") != marker
            if (prior["phase"] == "finished" and not pending_expansion) or prior["phase"] in (
                "budget_stopped",
                "needs_reconciliation",
            ):
                print(f"Frozen batch already ended: {prior['phase']}", flush=True)
                return
        retry_delay = args.interval
        while True:
            gate, sources = admit(work, previous, config, cohort, settle=args.settle)
            if args.command == "check" or not gate["ready"]:
                usage = usage_summary(work)
                heartbeat(
                    work,
                    "all_originals_verified" if gate["ready"] else "waiting_for_full_cohort",
                    new_verified=gate["new_verified"],
                    new_total=gate["new_total"],
                    historical_verified=gate["historical_total"] - len(gate["missing_historical"]),
                    errors=gate["errors"],
                    expected_local_inbox=config["input_dirs"][-1],
                    missing_files=[v["name"] for v in gate["new"] if not v["verified"]],
                    spent_usd=usage["spent_usd"],
                    held_usd=usage["held_usd"],
                    remaining_batch_usd=usage["remaining_usd"],
                )
                if args.command != "watch":
                    return
            else:
                phase = process(gate, sources, work, previous, args.frame_workers, args.api_workers)
                if args.command != "watch" or phase != "retry_preflight":
                    return
                time.sleep(retry_delay)
                retry_delay = min(1800, retry_delay * 2)
                continue
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
