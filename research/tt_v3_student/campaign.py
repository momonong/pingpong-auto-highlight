"""Directed OpenAI reviews and completion of the locked validation matrix."""

import argparse
import os
import sqlite3
import subprocess
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from research.tt_cluster_distill.frames import prepare_frames
from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save
from research.tt_v3_student.corpus import ASTRA, SOL, V3, jsonl, load, save_jsonl
from research.tt_v3_student.features import matrices

BATCH = "tt_v3_student_benchmark"
CAP = 50 * reviews.NANO
KEY_REF = "doppler:api-quota-broker/dev/OPENAI_API_KEY"
KEYSTORE = "https://api.doppler.com"
DRAWS = {"high_potential": 60, "hard_negative": 40}
PLANS = "directed_plan.json"
AUGMENTED = Path("dataset/tt_distill_v3_augmented.jsonl")
FAULT_TAGS = frozenset({"serve_fault", "net_error", "out_of_bounds"})


def api_key():
    result = subprocess.run(
        [
            "doppler",
            "secrets",
            "get",
            "OPENAI_API_KEY",
            "-p",
            "api-quota-broker",
            "-c",
            "dev",
            "--plain",
            "--no-check-version",
            "--attempts",
            "1",
            "--api-host",
            KEYSTORE,
        ],
        capture_output=True,
        timeout=30,
    )
    if result.returncode or not result.stdout.strip():
        raise RuntimeError("Doppler study key unavailable")
    return result.stdout.decode().strip()


def _spread(rows: list[dict], limit: int) -> list[dict]:
    groups = defaultdict(deque)
    for row in rows:
        groups[row["video_id"]].append(row)
    result = []
    for _ in range(limit):
        active = [group for group in groups.values() if group]
        if not active:
            break
        # Once every available film has contributed, continue in order of priority.
        covered = Counter(row["video_id"] for row in result)
        next_group = min(active, key=lambda group: covered[group[0]["video_id"]])
        result.append(next_group.popleft())
    return result


def select(corpus: dict, metadata: dict, predictions: dict, threshold: float) -> dict:
    historic = {(row["chunk_id"], row["model_tier"]) for row in corpus["base"]}
    features = {}
    for vid in corpus["sources"]:
        subset = [
            row["chunk_id"]
            for row in corpus["items"].values()
            if row["video_id"] == vid and row["kind"] == "candidate"
        ]
        if not subset:
            continue
        for name in ("bilateral_flow_p85", "motion_energy_p85"):
            values = sorted(metadata[chunk][name] for chunk in subset)
            for row in corpus["items"].values():
                if row["video_id"] != vid:
                    continue
                chunk = row["chunk_id"]
                level = metadata[chunk][name]
                features.setdefault(chunk, {})[name + "_percentile"] = float(
                    np.searchsorted(values, level, side="left") / len(values)
                )

    high, hard = [], []
    exploration_cutoff = max(0.50, threshold)
    for row in corpus["items"].values():
        chunk = row["chunk_id"]
        if chunk not in features:
            continue
        metrics = metadata[chunk]
        bilateral = features[chunk]["bilateral_flow_p85_percentile"]
        movement = features[chunk]["motion_energy_p85_percentile"]
        prob = predictions[chunk]["selection_probability"]
        streak = metrics["peak_streak"]
        evidence = dict(
            chunk_id=chunk,
            video_id=row["video_id"],
            timestamps=row["timestamps"],
            split=corpus["membership"][row["video_id"]],
            prior_rally_probability=prob,
            peak_streak=streak,
            bilateral_percentile=bilateral,
            movement_percentile=movement,
            abrupt_end=metrics["abrupt_end"],
        )
        if (
            row["kind"] == "candidate"
            and (streak >= 6 or bilateral >= 0.90)
            and (chunk, ASTRA) not in historic
        ):
            evidence_high = dict(
                evidence,
                trigger=[
                    trigger
                    for trigger, ok in (
                        ("at_least_6_consecutive_audio_peaks", streak >= 6),
                        ("top_10_percent_bilateral_flow", bilateral >= 0.90),
                    )
                    if ok
                ],
                priority=0.55 * min(streak / 9, 1.5) + 0.35 * bilateral + 0.1 * prob,
            )
            high.append(evidence_high)
        if movement >= 0.75 and prob < exploration_cutoff:
            priority = 0.54 * movement + 0.34 * (1 - prob)
            priority += 0.07 * (streak <= 3) + 0.05 * (metrics["abrupt_end"] > 0)
            hard.append(
                dict(
                    evidence,
                    trigger=["vigorous_motion_low_student_rally_probability"],
                    priority=priority,
                )
            )

    def by_priority(row):
        return (-row["priority"], row["chunk_id"])

    top = _spread(sorted(high, key=by_priority), DRAWS["high_potential"])
    high_ids = {r["chunk_id"] for r in top}
    edge = _spread(
        sorted((r for r in hard if r["chunk_id"] not in high_ids), key=by_priority),
        DRAWS["hard_negative"],
    )
    return {
        "high_potential": top,
        "hard_negative": edge,
        "eligibility": {"high": len(high), "hard": len(hard)},
        "hard_student_probability_cutoff": exploration_cutoff,
    }


def prepare(root: Path, work: Path, corpus: dict) -> dict:
    path = work / PLANS
    source_receipts = {
        key: digest(work / key)
        for key in ("features_complete.json", "rally_metrics.json", "rally_predictions.jsonl")
    }
    if path.exists():
        plan = read(path)
        if (
            plan["source_receipts"] != source_receipts
            or plan["cohort_sha256"] != corpus["archive_sha256"]
        ):
            raise ValueError("Frozen review plan inputs changed")
        return plan
    _, metadata = matrices(corpus, work)
    predictions = {x["chunk_id"]: x for x in jsonl(work / "rally_predictions.jsonl")}
    threshold = read(work / "rally_metrics.json")["threshold"]
    directed = select(corpus, metadata, predictions, threshold)
    observed = {(row["chunk_id"], row["model_tier"]) for row in corpus["base"]}
    benchmark = [
        {"chunk_id": row["chunk_id"], "model": tier}
        for row in corpus["split"]["val"]
        for tier in (SOL, ASTRA)
        if (row["chunk_id"], tier) not in observed
    ]
    plan = dict(
        directed,
        reference_fill=benchmark,
        source_receipts=source_receipts,
        cohort_sha256=corpus["archive_sha256"],
    )
    save(path, plan)
    return plan


def _jobs(plan: dict, items: dict, label: str, model: str) -> list[tuple]:
    return [(items[r["chunk_id"]], model, label, [label], None) for r in plan[label]]


def _attach_cache(root: Path, campaign: Path, items: dict, scheduled: dict) -> None:
    old = root / V3
    index = campaign / "frame_indexes"
    index.mkdir(exist_ok=True)
    for sha in {row["source_sha256"] for row in items.values()}:
        src, dest = old / "frame_indexes" / (sha + ".json"), index / (sha + ".json")
        if src.is_file() and not dest.exists():
            dest.symlink_to(src.resolve())
    for chunk, tiers in scheduled.items():
        for tier in tiers:
            n = str(reviews.FRAME_COUNTS[tier])
            existing, new = (base / "frames" / chunk / n for base in (old, campaign))
            if (existing / "frames.json").is_file() and not new.exists():
                new.parent.mkdir(parents=True, exist_ok=True)
                new.symlink_to(existing.resolve(), target_is_directory=True)


def _dispute(row: dict | None, metrics: dict) -> bool:
    return row is not None and (
        row["is_rally"]
        or row["confidence"] < 0.80
        or row["highlight_score"] >= 4.5
        or row["rally_type"] == "失誤"
        or bool(FAULT_TAGS.intersection(row["tags"]))
        or (metrics["abrupt_end"] > 0 and row["highlight_score"] >= 3.5)
    )


def _summarize(root: Path, work: Path, campaign: Path, corpus: dict, reviews_path: Path) -> dict:
    rows = jsonl(reviews_path)
    plan = read(work / PLANS)
    roles = defaultdict(list)
    for label in ("high_potential", "hard_negative", "reference_fill"):
        for item in plan[label]:
            roles[item["chunk_id"]].append(label)
    additions = [
        dict(
            row,
            augmentation_roles=roles[row["chunk_id"]],
            split=corpus["membership"][row["video_id"]],
            eligible_for_training=corpus["membership"][row["video_id"]] == "train",
        )
        for row in rows
    ]
    originals = [
        dict(
            row,
            augmentation_roles=[],
            split=corpus["membership"][row["video_id"]],
            eligible_for_training=corpus["membership"][row["video_id"]] == "train",
        )
        for row in corpus["base"]
    ]
    ids = [(x["chunk_id"], x["model_tier"], x["review_batch"]) for x in (*originals, *additions)]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset has a duplicated review attempt")
    target = root / AUGMENTED
    save_jsonl(target, originals + additions)
    hard = {}
    for row in additions:
        chunk = row["chunk_id"]
        if "hard_negative" in row["augmentation_roles"] and (
            chunk not in hard or row["model_tier"] == ASTRA
        ):
            hard[chunk] = row
    result = {
        "dataset_sha256": digest(target),
        "base_rows": len(originals),
        "new_rows": len(additions),
        "new_windows": len({r["chunk_id"] for r in additions}),
        "roles": dict(Counter(role for r in additions for role in r["augmentation_roles"])),
        "new_rally_at_least_8": len(
            {r["chunk_id"] for r in additions if r["is_rally"] and r["highlight_score"] >= 8}
        ),
        "new_train_rally_at_least_8": len(
            {
                r["chunk_id"]
                for r in additions
                if r["split"] == "train" and r["is_rally"] and r["highlight_score"] >= 8
            }
        ),
        "hard_negatives_validated": sum(not row["is_rally"] for row in hard.values()),
        "hard_explicit_faults": sum(
            bool(FAULT_TAGS.intersection(row["tags"])) or row["rally_type"] == "失誤"
            for row in hard.values()
        ),
        "usage": reviews.usage_summary(campaign, batch=BATCH, cap=CAP),
    }
    save(work / "augmentation.json", result)
    return result


def run(root: Path, work: Path, corpus: dict, workers: int, *, materialize: bool = False) -> dict:
    trajectory = work / "campaign_with_trajectory.json"
    rewatch = work / "campaign_with_rewatch.json"
    if rewatch.is_file():
        projected = read(trajectory if trajectory.is_file() else rewatch)
        if digest(root / AUGMENTED) != projected["dataset_sha256"]:
            raise ValueError("Augmented dataset differs from the approved rewatch projection")
        return projected
    plan = prepare(root, work, corpus)
    campaign = work / "openai"
    campaign.mkdir(exist_ok=True)
    reviews_path = campaign / "new_reviews.jsonl"
    hard_ids = {r["chunk_id"] for r in plan["hard_negative"]}
    scheduled = defaultdict(set)
    for key, tier in (("high_potential", ASTRA), ("hard_negative", SOL)):
        for row in plan[key]:
            scheduled[row["chunk_id"]].add(tier)
    for row in plan["reference_fill"]:
        scheduled[row["chunk_id"]].add(row["model"])
    items = {
        chunk: dict(
            corpus["items"][chunk],
            selected=True,
            historical_sample=False,
            label_scope=BATCH,
            review_focus="hard_negative" if chunk in hard_ids else None,
        )
        for chunk in scheduled
    }
    binding = {
        "batch": BATCH,
        "cap_nusd": CAP,
        "endpoint": reviews.ENDPOINT,
        "rates_nusd": {model: list(reviews.RATES[model]) for model in (SOL, ASTRA)},
        "frame_counts": reviews.FRAME_COUNTS,
        "max_output_tokens": reviews.MAX_OUTPUT,
        "input_token_bound_pad": reviews.INPUT_PAD,
        "plan_sha256": digest(work / PLANS),
        "selected_identity": reviews._sha(items),
        "price_source": reviews.PRICE_SOURCE,
        "credential_ref": KEY_REF,
        "rubric": reviews.RUBRIC,
        "prompt_version": reviews.PROMPT_VERSION,
    }
    with reviews.prior._exclusive_driver(
        campaign / ".review_driver.lock", "Student reviews already active"
    ):
        for chunk in hard_ids:
            scheduled[chunk].add(ASTRA)
        _attach_cache(root, campaign, items, scheduled)
        if materialize:
            frame_jobs = [
                (items[chunk], reviews.FRAME_COUNTS[tier])
                for chunk, tiers in scheduled.items()
                for tier in tiers
            ]
            with ThreadPoolExecutor(max_workers=min(workers, 3)) as pool:
                _ = list(pool.map(lambda job: prepare_frames(*job, campaign), frame_jobs))
            return {"prepared_frame_sets": len(frame_jobs), "jobs": len(items)}
        if reviews.ENDPOINT != "https://api.openai.com/v1/responses":
            raise ValueError("This campaign uses the direct OpenAI Responses API only")
        if set(reviews.STAGES) != {SOL, ASTRA} or (
            tuple(reviews.RATES[SOL]) != (2000, 100, 2500, 5000, 10000)
            or tuple(reviews.RATES[ASTRA]) != (8000, 400, 10000, 20000, 40000)
        ):
            raise ValueError("Configured teacher pricing differs from confirmed Standard rates")
        ledger = reviews._Ledger(
            campaign,
            reviews_path,
            items,
            binding,
            credential_loader=api_key,
            credential_ref=KEY_REF,
        )
        with closing(ledger.connection):
            high = _jobs(plan, items, "high_potential", ASTRA)
            hard_sol = _jobs(plan, items, "hard_negative", SOL)
            history = {}
            previous = root / V3
            smoke = [*high[:1], *hard_sol[:1]]
            gaps = reviews._run_stage(ledger, smoke, 2, history, previous)
            for item, model, *_ in smoke:
                key = item["chunk_id"], model
                if not any(record["status"] == "completed" for record in ledger.attempts(key)):
                    attempts = ledger.attempts(key)
                    state = gaps.get(key) or (attempts[-1]["status"] if attempts else "not sent")
                    save(
                        work / "campaign_preflight_hold.json",
                        {
                            "model": model,
                            "status": state,
                            "usage": reviews.usage_summary(campaign, batch=BATCH, cap=CAP),
                        },
                    )
                    raise RuntimeError(f"A planned real clip did not verify ({model}: {state})")
            print("Verified first planned clip on both OpenAI model tiers.", flush=True)
            gaps.update(
                reviews._run_stage(ledger, high[1:] + hard_sol[1:], workers, history, previous)
            )
            parsed = {(r["chunk_id"], r["model_tier"]): r for r in jsonl(reviews_path)}
            hard_astra = [
                (item, ASTRA, "hard_negative_dispute", ["hard_negative_dispute"], threshold)
                for item, _, _, _, threshold in hard_sol
                if _dispute(parsed.get((item["chunk_id"], SOL)), plan_entry(plan, item))
            ]
            save(work / "hard_astra_selection.json", [x[0]["chunk_id"] for x in hard_astra])
            completed_phase = _summarize(root, work, campaign, corpus, reviews_path)
            print(
                f"Directed reviews reconciled before second pass: {completed_phase['new_rows']}",
                flush=True,
            )
            ref = [
                (items[r["chunk_id"]], r["model"], "reference_fill", ["reference_fill"], None)
                for r in plan["reference_fill"]
            ]
            gaps.update(reviews._run_stage(ledger, hard_astra + ref, workers, history, previous))
            requested = {
                (item["chunk_id"], model)
                for item, model, *_ in (high + hard_sol + hard_astra + ref)
            }
            complete = {(r["chunk_id"], r["model_tier"]) for r in jsonl(reviews_path)}
            not_done = [
                {
                    "chunk_id": key[0],
                    "model": key[1],
                    "status": gaps.get(key)
                    or (ledger.attempts(key)[-1]["status"] if ledger.attempts(key) else "missing"),
                }
                for key in sorted(requested - complete)
            ]
            summary = _summarize(root, work, campaign, corpus, reviews_path)
            summary.update(
                phase_requested=len(requested),
                phase_completed=len(requested & complete),
                gaps=not_done,
                budget_stopped=ledger.budget_stopped,
            )
            save(work / "campaign_status.json", summary)
            return summary


def plan_entry(plan: dict, row: dict) -> dict:
    return next(x for x in plan["hard_negative"] if x["chunk_id"] == row["chunk_id"])


def read_ledger(location: Path) -> list[dict]:
    db = (location / reviews.JOURNAL).resolve()
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        return reviews._load_records(connection)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "frames", "run", "usage"))
    for key in ("root", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    args = parser.parse_args()
    os.umask(0o077)
    root, work = args.root.resolve(), args.work.resolve()
    if args.mode == "usage":
        print(readable_usage(work), flush=True)
        return
    corpus = load(root)
    if args.mode == "plan":
        plan = prepare(root, work, corpus)
        for role in ("high_potential", "hard_negative", "reference_fill"):
            print(role, len(plan[role]), flush=True)
        print("eligible", plan["eligibility"], flush=True)
        return
    summary = run(root, work, corpus, args.workers, materialize=args.mode == "frames")
    print({key: val for key, val in summary.items() if key != "gaps"}, flush=True)


def readable_usage(work: Path) -> dict:
    return reviews.usage_summary(work / "openai", batch=BATCH, cap=CAP)


if __name__ == "__main__":
    main()
