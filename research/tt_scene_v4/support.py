"""Collect focused scene controls from the five existing training recordings."""

import argparse
import os
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4 import features, review
from research.tt_v3_student import corpus as v3
from research.tt_v3_student.ranking import canonical

BATCH = "tt_scene_distill_v4_training_support"
DATASET = Path("dataset/tt_scene_distill_v4_training_support.jsonl")
DIRECTORY = "training_support"
COUNTS = (("entry_ambient", 2), ("repeated_exchange", 3), ("idle_false_positive_risk", 2))


def stable_parent(work: Path) -> tuple[dict, dict]:
    previous = read(work / "review_status.json")
    usage = reviews.usage_summary(work / "openai", batch=review.BATCH, cap=review.CAP)
    if (
        previous["smoke_only"]
        or previous["planned"] != previous["completed"]
        or usage != previous["usage"]
        or usage["unknown_count"]
        or usage["active_reserved_count"]
    ):
        raise ValueError("The original V4 campaign must be settled before allocating support")
    return previous, usage


def plan(root: Path, work: Path, cohort: dict) -> dict:
    directory = work / DIRECTORY
    marker = directory / "plan.json"
    base, usage = stable_parent(work)
    hashes = {
        "parent_plan_sha256": digest(work / "plan.json"),
        "parent_dataset_sha256": base["dataset_sha256"],
        "trial_predictions_sha256": digest(work / "second_fit/predictions.jsonl"),
        "features_sha256": digest(work / "features.json"),
    }
    if base["dataset_sha256"] != digest(root / review.DATASET):
        raise ValueError("The original V4 projection has changed")
    remaining = review.CAP - round(usage["spend_upper_usd"] * reviews.NANO)
    if marker.exists():
        existing = read(marker)
        if existing["input_sha256"] != hashes or existing["cap_nusd"] != remaining:
            raise ValueError("The support budget or source inputs changed")
        return existing
    if remaining <= 0:
        raise ValueError("The V4 experiment has no unspent budget")
    held = {r["chunk_id"] for r in read(work / "plan.json")["items"]}
    signals = features.load(work, cohort)
    old = canonical(v3.jsonl(root / review.PRIOR_DATASET))
    pred = {r["chunk_id"]: r for r in v3.jsonl(work / "second_fit/predictions.jsonl")}
    emitted = []

    def strength(reason, item):
        key = item["chunk_id"]
        row, p = signals[key], pred[key]["scene_probabilities"]
        clip = row["rhythm"]
        density, context = clip["density"], row["context_rhythm"]["density"]
        start = item["timestamps"]["start"]
        if reason == "entry_ambient":
            return (start <= 70, -start + 3 * p["match_play"])
        if reason == "repeated_exchange":
            valid = clip["valid_intervals"] >= 5
            variance = clip["gap_variance_sec2"] if valid else 0.25
            return (valid, 1.9 * p["drill"] + density - 3.0 * variance)
        known_nonplay = key in old and not old[key]["is_rally"] and old[key]["confidence"] >= 0.80
        return (
            p["match_play"] >= 0.50,
            2.4 * p["match_play"]
            + 0.45 * known_nonplay
            - min(density, 2)
            - max(density - context, 0),
        )

    for vid, source in sorted(cohort["sources"].items()):
        if cohort["membership"][vid] != "train":
            continue
        pool = [r for k, r in cohort["items"].items() if r["video_id"] == vid and k not in held]
        selected = []
        for reason, count in COUNTS:
            ordered = sorted(pool, key=lambda r: strength(reason, r), reverse=True)
            for item in ordered:
                key = item["chunk_id"]
                start, end = (item["timestamps"][k] for k in ("start", "end"))
                center = 0.5 * (start + end)
                if any(key == k or abs(center - t) < 7.5 for k, t in selected):
                    continue
                frames, pixels, margin = review.REVIEW_SIZES[review.SOL]
                left, right = max(0, start - margin), min(source["duration"], end + margin)
                proxy = signals[key]["pre_serve_pause_proxy"]
                starts = [proxy["restart_sec"]] if proxy else []
                view = {
                    "timestamps": {"start": left, "end": right},
                    "kind": "candidate",
                    "review_pixels": pixels,
                    "review_sample_times": review.target_times(left, right, frames, starts),
                }
                prior = old.get(key, {})
                emitted.append(
                    dict(
                        item,
                        selected=True,
                        split="train",
                        selection_reason=reason,
                        original_highlight_score=prior.get("highlight_score"),
                        original_visible_strokes=prior.get("visible_strokes"),
                        audio_streak_proxy=signals[key]["rhythm"]["longest_streak"],
                        views={review.SOL: view},
                    )
                )
                selected.append((key, center))
                count -= 1
                if not count:
                    break
    if not 0 < len(emitted) <= 35 or len({r["chunk_id"] for r in emitted}) != len(emitted):
        raise ValueError("Support draw must be a bounded set of new training windows")
    result = {
        "astra": False,
        "batch": BATCH,
        "cap_nusd": remaining,
        "rubric": review.RUBRIC,
        "input_sha256": hashes,
        "dataset": DATASET.as_posix(),
        "expected_windows": len(emitted),
        "selection": dict(Counter(r["selection_reason"] for r in emitted)),
        "items": emitted,
    }
    save(marker, result)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan", "run"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    work = root / features.WORK
    with (work / "review.lock").open("a") as mutex:
        flock(mutex, LOCK_EX | LOCK_NB)
        frozen = plan(root, work, v3.load(root))
        print(frozen["selection"], flush=True)
        if args.phase == "run":
            review.run(root, work / DIRECTORY, frozen, smoke=False, workers=args.workers)


if __name__ == "__main__":
    main()
