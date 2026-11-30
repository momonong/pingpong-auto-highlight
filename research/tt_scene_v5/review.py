"""Frozen, billable V5 evidence collection for two kinds of cross-session errors."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4 import features as v4_features
from research.tt_scene_v4 import review as v4_review
from research.tt_scene_v5 import corpus
from research.tt_v3_student import corpus as prior
from research.tt_v3_student.campaign import KEY_REF, api_key

BATCH = "tt_scene_distill_v5_cross_session"
VERSION = "v5_observable_play_sequence_1"
CAP = 75 * reviews.NANO
SOL, ASTRA = prior.SOL, prior.ASTRA
TARGET = 45
BAND = (0.45, 0.65)
VIEWS = {SOL: (18, 768, 6.0), ASTRA: (24, 1024, 9.0)}
SCENES = ("match_play", "warm_up_drill", "idle", "uncertain")


def _draw(carried: list[dict], rows: list[dict], weight, sessions: list[str]) -> list[dict]:
    by_session = defaultdict(list)
    chosen = list(carried)
    used = {r["chunk_id"] for r in chosen}
    for r in sorted(rows, key=lambda x: (-weight(x), x["chunk_id"])):
        by_session[r["session_id"]].append(r)
    counts = Counter(r["session_id"] for r in carried)
    while len(chosen) < TARGET:
        queues = sorted((g for g in sessions if by_session[g]), key=lambda g: (counts[g], g))
        if not queues:
            break
        group = queues[0]
        row = by_session[group].pop(0)
        if row["chunk_id"] in used:
            continue
        center = sum(row["timestamps"].values()) / 2
        if any(
            r["video_id"] == row["video_id"]
            and abs(sum(r["timestamps"].values()) / 2 - center) < 5.0
            for r in chosen
        ):
            continue
        chosen.append(row)
        used.add(row["chunk_id"])
        counts[group] += 1
    return chosen


def plan(root: Path) -> dict:
    work = root / corpus.WORK
    stored = work / "review_plan.json"
    filenames = ("source_manifest.json", "feature_receipt.json", "v4_exact_replay.json")
    proof = {name: digest(work / name) for name in filenames}
    if stored.is_file():
        saved = read(stored)
        if saved["source_hashes"] != proof or saved["rubric"] != VERSION:
            raise ValueError("V5 review plan is locked to the exact originals and feature schema")
        return saved
    mf = corpus.source_manifest(root)
    items = read(work / "candidate_windows.json")
    features = read(work / "window_signals.json")
    previous = read(work / "v4_exact_replay.json")
    misses, false_drills = set(previous["misses"]), set(previous["drills"])
    old_labels = prior.jsonl(root / v4_review.DATASET) + prior.jsonl(
        root / "dataset/tt_scene_distill_v4_training_support.jsonl"
    )
    serves = {r["chunk_id"] for r in old_labels if r["serve_present"]}
    v4_views = {
        r["chunk_id"]: r for r in prior.jsonl(root / v4_features.WORK / "predictions.jsonl")
    }
    sessions = list(mf["sessions"])

    def match_risk(item):
        key = item["chunk_id"]
        row = features[key]
        return (
            1.75 * (key in misses)
            + 1.5 * row["opposition"]
            + 0.2 * (key in serves)
            + 0.12 * min(row["burst"], 12) / 12
        )

    def drill_risk(item):
        key = item["chunk_id"]
        row = features[key]
        p = v4_views.get(key, {}).get("scene_probabilities", {}).get("drill", 0.0)
        variance = row["rhythm_variance"] if row["rhythm_variance"] is not None else 0.22
        tempo = min(row["burst"], 24) / 12 + (0.1 - variance) * 6
        return 2.5 * p + tempo + 0.27 * min(row["peak_density"], row["context_density"])

    eligible_match = [
        item
        for key, item in items.items()
        if item["kind"] == "candidate"
        and key not in false_drills
        and BAND[0] <= features[key]["local_score"] <= BAND[1]
        and features[key]["impact_count"] >= 3
        and features[key]["opposition"] >= 0.20
    ]
    match = _draw([], eligible_match, match_risk, sessions)
    used = {r["chunk_id"] for r in match}
    carried = [items[key] for key in sorted(false_drills - used)]
    eligible_drill = [
        item
        for key, item in items.items()
        if item["kind"] == "candidate"
        and key not in used
        and key not in serves
        and features[key]["impact_count"] >= 5
        and features[key]["burst"] >= 4
        and features[key]["rhythm_variance"] is not None
    ]
    drill = _draw(carried, eligible_drill, drill_risk, sessions)
    if not (40 <= len(match) <= 50 and 40 <= len(drill) <= 50):
        raise ValueError(
            f"Insufficient candidates in the fixed sampling bands: {len(match)} / {len(drill)}"
        )
    selected = []
    for purpose, rows, models in (
        ("cross_session_match_miss", match, (SOL, ASTRA)),
        ("cross_session_drill_risk", drill, (ASTRA,)),
    ):
        for item in rows:
            key = item["chunk_id"]
            source = mf["sources"][item["video_id"]]
            start, end = (item["timestamps"][a] for a in ("start", "end"))
            anchor = features[key]["first_impact_sec"]
            views = {}
            for tier in models:
                count, pixels, padding = VIEWS[tier]
                left, right = max(0.0, start - padding), min(source["duration"], end + padding)
                views[tier] = {
                    "kind": "candidate",
                    "timestamps": {"start": left, "end": right},
                    "review_pixels": pixels,
                    "review_sample_times": v4_review.target_times(
                        left, right, count, [anchor] if anchor is not None else []
                    ),
                }
            selected.append(
                dict(
                    item,
                    selected=True,
                    selection_reason=purpose,
                    split="loso",
                    views=views,
                    original_highlight_score=None,
                    original_visible_strokes=None,
                    audio_streak_proxy=features[key]["burst"],
                    local_score=features[key]["local_score"],
                    v4_true_miss=key in misses,
                    v4_false_drill=key in false_drills,
                )
            )
    if len({r["chunk_id"] for r in selected}) != len(selected):
        raise ValueError("The two independent targeted draws contain a duplicate window")
    outcome = {
        "batch": BATCH,
        "cap_nusd": CAP,
        "rubric": VERSION,
        "source_hashes": proof,
        "eligible_match": len(eligible_match),
        "eligible_drill": len(eligible_drill),
        "by_track_group": dict(
            Counter(r["selection_reason"] + "/" + r["session_id"] for r in selected)
        ),
        "items": selected,
    }
    save(stored, outcome)
    return outcome


def request(item, provider, work):
    envelope, proof = v4_review.request(item, provider, work)
    envelope["instructions"] += (
        "\n這是跨場次盲審。可信的比賽證據包括可辨的一分重啟、發接球、變線改節奏、"
        "主動移位應對或一分後的重置。warm_up_drill 表示規律餵球、固定線路或重複練習。"
        "一樣快的連續拍本身無法證明練球。如果看不到拋球或球路，請明確保留不確定性。"
        "Astra 跟 Sol 都用原片時序。請用可回看的動作描述簡要列出影格，並說明精彩度依據。"
        "有比賽場景才給 highlight_score 1 至 10 分，其他場景給 null。"
        "tactical_rally 用可見落點、節奏或站位應對判斷。無足夠證據時給 null。"
    )
    fmt = envelope["text"]["format"]
    fmt["name"] = "tt_v5_match_scene_evidence"
    schema = fmt["schema"]
    properties = schema["properties"]
    properties["scene_type"]["enum"] = list(SCENES)
    properties["highlight_score"] = {"type": ["number", "null"], "minimum": 1, "maximum": 10}
    properties["tactical_rally"] = {"type": ["boolean", "null"]}
    properties["visible_strokes"] = {"type": ["integer", "null"], "minimum": 0, "maximum": 100}
    schema["required"].extend(["highlight_score", "tactical_rally", "visible_strokes"])
    return envelope, proof


def decode(record, item, body):
    raw = json.loads(
        "".join(
            c["text"]
            for reply in body["output"]
            if reply["type"] == "message"
            for c in reply.get("content", [])
            if c["type"] == "output_text"
        )
    )
    if raw["scene_type"] not in SCENES:
        raise ValueError("Invalid V5 scene label")
    score = raw["highlight_score"]
    if raw["scene_type"] == "match_play":
        if type(score) not in (int, float) or not 1 <= score <= 10:
            raise ValueError("Match quality must have a score from 1 to 10")
    elif score is not None:
        raise ValueError("Drills and idle intervals do not receive a quality target")
    if raw["tactical_rally"] is not None and type(raw["tactical_rally"]) is not bool:
        raise ValueError("Tactical exchange state is invalid")
    strokes = raw["visible_strokes"]
    if strokes is not None and (type(strokes) is not int or not 0 <= strokes <= 100):
        raise ValueError("Visible stroke count is invalid")
    canonical = raw | {
        "scene_type": "drill" if raw["scene_type"] == "warm_up_drill" else raw["scene_type"]
    }
    wrapped = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(canonical)}]}
        ]
    }
    verified = v4_review.decode(record, item, wrapped)
    return verified | {"scene_type": raw["scene_type"]}


def row(item, record):
    return v4_review.row(item, record) | {
        "session_id": item["session_id"],
        "local_score": item["local_score"],
        "v4_true_miss": item["v4_true_miss"],
        "v4_false_drill": item["v4_false_drill"],
    }


def run(root: Path, locked: dict, workers: int, *, smoke: bool) -> None:
    if not 1 <= workers <= 6 or (reviews.SOL, reviews.ASTRA) != (SOL, ASTRA):
        raise ValueError("V5 uses one to six workers and the exact OpenAI Sol/Astra IDs")
    work = root / corpus.WORK
    cache = work / "openai"
    cache.mkdir(exist_ok=True)
    links = cache / "frame_indexes"
    links.mkdir(exist_ok=True)
    items = {r["chunk_id"]: r for r in locked["items"]}
    for sha in {r["source_sha256"] for r in items.values()}:
        indices = root / prior.V3 / "frame_indexes" / (sha + ".json")
        alias = links / indices.name
        if indices.is_file() and not alias.exists():
            alias.symlink_to(indices.resolve())
    data = root / corpus.DATASET
    binding = {
        "batch": BATCH,
        "cap_nusd": CAP,
        "rubric": VERSION,
        "plan_sha256": reviews._sha(locked),
        "dataset": str(data),
        "credential_ref": KEY_REF,
        "endpoint": reviews.ENDPOINT,
    }
    ledger = reviews._Ledger(
        cache,
        data,
        items,
        binding,
        credential_loader=api_key,
        credential_ref=KEY_REF,
        label_decoder=decode,
        row_builder=row,
    )
    jobs = [(item, provider) for item in items.values() for provider in item["views"]]
    if smoke:
        jobs = [
            jobs[0],
            next(j for j in jobs if j[0]["selection_reason"] == "cross_session_drill_risk"),
        ]

    def send(job):
        item, provider = job
        chunk = item["chunk_id"]
        try:
            with ledger.condition:
                if not ledger.pending((chunk, provider)):
                    return None
                ledger.check_dispatch(provider)
            envelope, proof = request(item, provider, cache)
            reviews._submit_review(
                ledger,
                item,
                provider,
                envelope,
                {
                    "batch": BATCH,
                    "chunk_id": chunk,
                    "model": provider,
                    "item_sha256": reviews._sha(item),
                    "frame_proof": proof,
                    "review_reason": item["selection_reason"],
                },
                VERSION,
                "v5_cross_session_hard_case",
            )
        except (reviews.ReviewGap, reviews.BudgetReached) as exc:
            return (chunk, provider, str(exc) or "budget_stop")
        except BaseException:
            with ledger.condition:
                ledger.fatal = True
                ledger.condition.notify_all()
            raise
        return None

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            failures = [r for r in executor.map(send, jobs) if r is not None]
    finally:
        with closing(ledger.connection):
            used = reviews._totals(
                list(ledger.records.values()), ledger.budget_stopped, batch=BATCH, cap=CAP
            )
            observations = prior.jsonl(data)
            status = {
                "smoke": smoke,
                "usage": used,
                "planned": dict(Counter(provider for _, provider in jobs)),
                "completed": dict(Counter(r["model_tier"] for r in observations)),
                "dataset_sha256": digest(data),
            }
            save(work / "review_status.json", status)
            print(json.dumps({k: v for k, v in status.items() if k != "usage"}), flush=True)
    if failures:
        save(work / "review_gaps.json", failures)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan", "smoke", "run"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    with (root / corpus.WORK / "review.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        frozen = plan(root)
        print(frozen["by_track_group"], flush=True)
        if args.phase != "plan":
            run(root, frozen, args.workers, smoke=args.phase == "smoke")


if __name__ == "__main__":
    main()
