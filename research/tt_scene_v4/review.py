"""Freeze 100 candidate windows and collect metered scene labels from OpenAI."""

# ruff: noqa: RUF001

import argparse
import base64
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import numpy as np

from research.tt_cluster_distill.frames import prepare_frames
from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save
from research.tt_highlights_v1.judge import object_schema
from research.tt_scene_v4 import features
from research.tt_v3_student import corpus as v3
from research.tt_v3_student.campaign import KEY_REF, api_key
from research.tt_v3_student.ranking import canonical

BATCH = "tt_scene_distill_v4"
RUBRIC = "v4_scene_point_structure_1"
CAP = 45 * reviews.NANO
DATASET = Path("dataset/tt_scene_distill_v4.jsonl")
PRIOR_DATASET = Path("dataset/tt_distill_v3_augmented.jsonl")
SOL, ASTRA = v3.SOL, v3.ASTRA
CLASSES = ("match_play", "drill", "idle")
SCENES = (*CLASSES, "uncertain")
SIGNALS = ("point_sequence", "repeated_exchange", "no_play", "insufficient_evidence")
REVIEW_SIZES = {SOL: (20, 768, 6), ASTRA: (32, 1024, 10)}
ASTRA_LIMIT = 30
SMOKE_LIMIT = 4

PROMPT = """你是桌球影片審查員。判定目標時間窗的場景。窗外連續影格僅提供脈絡。只判主桌。
match_play 是依發球、接發、可終止成一分及重新開球的比賽式相持。短回合或沒有拍到首球仍可能是比賽。
drill 是暖身或訓練，例如連續同側／定點對打、固定路線、持續重覆餵球或動作模式。節奏快、來回多、
有精彩擊球或練習發球，仍可能是 drill。idle 包括等候、站著、撿球、在場邊走動而目標段無交換。
僅憑服裝、場地、長短、活躍程度，以及沒有看見發球，都不能判定場景。證據不足或混場且不能決定，
填 uncertain。區分擊球後死球的有界一分和練習中間漏接後繼續餵球。勿因窗外一分替目標窗加分。
serve_present 僅在目標窗看見可辨的發球動作才為 true，包含可能是練發球。true 時以 serve_frame
指向該幀，並在 evidence_events 寫下可見動作；沒拍到或無法認定填 false 及 null。
用 1 到 5 筆可回看片段證據，標示支持判定的影格編號和一句可見內容。至少一筆在目標窗內。
signal 選 point_sequence、repeated_exchange、no_play、insufficient_evidence 中最符合的可見型態。
以一句繁體中文解釋判定和不確定處。若球、拋球或終止動作太模糊，說明限制，勿自行補完。"""


def target_times(left: float, right: float, count: int, restarts: list[float]) -> list[float]:
    dense = [t + offset for t in restarts for offset in (-0.42, -0.18, 0.0, 0.18, 0.36)]
    dense = sorted({round(t, 5) for t in dense if left + 0.08 < t < right - 0.09})
    # A grid covers the preceding and following play. Additional authentic
    # frames around acoustic relaunches make the pre-serve gesture inspectable.
    grid = np.linspace(left + 0.08, right - 0.09, count - len(dense))
    return sorted([*dense, *grid.tolist()])


def plan(root: Path, work: Path, cohort: dict) -> dict:
    v3_work = root / features.PREVIOUS
    marker = work / "plan.json"
    hashes = {
        "frozen_checkpoint": cohort["archive_sha256"],
        "previous_dataset": digest(root / PRIOR_DATASET),
        "v3_features": digest(v3_work / "features_complete.json"),
    }
    if marker.exists():
        existing = read(marker)
        if existing["input_sha256"] != hashes or existing["rubric"] != RUBRIC:
            raise ValueError("The scene review plan inputs changed")
        return existing
    from research.tt_v3_student.features import matrices

    _, local = matrices(cohort, v3_work)
    targets = canonical(v3.jsonl(root / PRIOR_DATASET))
    eligible = [r for k, r in targets.items() if cohort["items"][k]["kind"] == "candidate"]
    high = sorted(eligible, key=lambda r: (-r["highlight_score"], -r["confidence"], r["chunk_id"]))[
        :50
    ]
    chosen = {r["chunk_id"] for r in high}

    def long_key(r):
        sequence = local[r["chunk_id"]]["peak_streak"]
        count = r.get("visible_strokes")
        return (-(count if count is not None else sequence), -r["highlight_score"], r["chunk_id"])

    long = sorted((r for r in eligible if r["chunk_id"] not in chosen), key=long_key)[:50]
    if len(high) + len(long) != 100:
        raise ValueError("The frozen dataset has too few scene candidates")
    v3_tracks = {}
    for vid, source in cohort["sources"].items():
        data = v3_work / v3.FEATURE_VERSION / f"{vid}.npz"
        proof = read(data.with_suffix(".json"))
        if proof["source_sha256"] != source["sha256"] or proof["data_sha256"] != digest(data):
            raise ValueError("The transient source for the scene plan differs from V3")
        with np.load(data, allow_pickle=False) as cache:
            v3_tracks[vid] = (cache["hits"], features.energy_track(cache["motion"]))
    items = []
    for reason, group in (("high_score", high), ("long_exchange", long)):
        for priority, old in enumerate(group, start=1):
            chunk = old["chunk_id"]
            source = cohort["items"][chunk]
            vid = source["video_id"]
            original = cohort["sources"][vid]
            start, end = (source["timestamps"][k] for k in ("start", "end"))
            peaks, motion = v3_tracks[vid]
            surroundings = peaks[(peaks >= start - 7) & (peaks <= end + 7)]
            candidates = sorted(
                features.restart_cues(surroundings, motion, start - 0.8, end),
                key=lambda r: (-r["quiet_motion_fraction"], -r["quiet_gap_seconds"]),
            )
            restarts = []
            for cue in candidates:
                mark = cue["restart_sec"]
                if all(abs(mark - previous) > 1.25 for previous in restarts):
                    restarts.append(mark)
                if len(restarts) == 2:
                    break
            views = {}
            for model, (count, pixels, margin) in REVIEW_SIZES.items():
                left, right = max(0, start - margin), min(original["duration"], end + margin)
                views[model] = {
                    "timestamps": {"start": left, "end": right},
                    "review_pixels": pixels,
                    "review_sample_times": target_times(
                        left, right, count, restarts[: 1 if model == SOL else 2]
                    ),
                }
            items.append(
                dict(
                    source,
                    selected=True,
                    split=cohort["membership"][vid],
                    selection_reason=reason,
                    priority_within_group=priority,
                    original_highlight_score=old["highlight_score"],
                    original_visible_strokes=old.get("visible_strokes"),
                    audio_streak_proxy=local[chunk]["peak_streak"],
                    views=views,
                )
            )
    result = {
        "batch": BATCH,
        "rubric": RUBRIC,
        "cap_nusd": CAP,
        "input_sha256": hashes,
        "eligible_candidate_rows": len(eligible),
        "selection": dict(Counter((r["selection_reason"] + "/" + r["split"]) for r in items)),
        "items": items,
    }
    save(marker, result)
    return result


def request(item: dict, model: str, work: Path) -> tuple[dict, dict]:
    view = item["views"][model]
    count = len(view["review_sample_times"])
    proof, paths = prepare_frames(item | view, count, work)
    if (
        proof["is_complete"] is not True
        or proof["source_sha256"] != item["source_sha256"]
        or proof["interval_seconds"] != view["timestamps"]
        or len(set(proof["frame_pts"])) != count
    ):
        raise ValueError("Scene request requires complete, ordered original frames")
    metadata = {
        "target_window_source_seconds": item["timestamps"],
        "source_seconds_for_frames_1_to_n": [round(t, 5) for t in proof["frame_source_sec"]],
    }
    content = [{"type": "input_text", "text": reviews._json(metadata).decode()}]
    for path, checksum in zip(paths, proof["sha256"], strict=True):
        image = path.read_bytes()
        if not image.startswith(b"\xff\xd8") or hashlib.sha256(image).hexdigest() != checksum:
            raise ValueError("Original frame bytes differ from their receipt")
        content.append(
            {
                "type": "input_image",
                "detail": "high",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
            }
        )
    frame_num = {"type": "integer", "minimum": 1, "maximum": count}
    schema = object_schema(
        {
            "scene_type": {"type": "string", "enum": list(SCENES)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "serve_present": {"type": "boolean"},
            "serve_frame": dict(frame_num, type=["integer", "null"]),
            "signal": {"type": "string", "enum": list(SIGNALS)},
            "evidence_events": {
                "type": "array",
                "minItems": 1,
                "maxItems": 5,
                "items": object_schema({"frame": frame_num, "observation": {"type": "string"}}),
            },
            "brief_reason": {"type": "string"},
        }
    )
    instruction = PROMPT
    if model == ASTRA:
        instruction += (
            "\n這是盲態複判。用前後場景檢查『重複模式持續』與『獨立一分結束後重置』；"
            "先依目標窗本身的畫面定位。"
        )
    envelope = {
        "model": model,
        "instructions": instruction,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": "xhigh" if model == ASTRA else "high"},
        "truncation": "disabled",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "table_tennis_scene",
                "strict": True,
                "schema": schema,
            }
        },
    }
    return envelope, dict(proof, manifest=f"frames/{item['chunk_id']}/{count}/frames.json")


def decode(record: dict, item: dict, body: dict) -> dict:
    label = json.loads(
        "".join(
            content["text"]
            for output in body["output"]
            if output["type"] == "message"
            for content in output.get("content", [])
            if content["type"] == "output_text"
        )
    )
    proof = record["frame_proof"]
    times, points = proof["frame_source_sec"], proof["frame_pts"]
    start, end = (item["timestamps"][k] for k in ("start", "end"))
    reason = label["brief_reason"]
    confidence = label["confidence"]
    if (
        label["scene_type"] not in SCENES
        or label["signal"] not in SIGNALS
        or type(confidence) not in (float, int)
        or not 0 <= confidence <= 1
        or type(label["serve_present"]) is not bool
        or not isinstance(reason, str)
        or not reason.strip()
        or not isinstance(label["evidence_events"], list)
        or not 1 <= len(label["evidence_events"]) <= 5
    ):
        raise ValueError("Scene label violates its schema")
    events = []
    for entry in label["evidence_events"]:
        frame, observation = entry["frame"], entry["observation"]
        if type(frame) is not int or not 1 <= frame <= len(times) or not observation.strip():
            raise ValueError("Scene observation lacks a source frame")
        events.append(dict(entry, source_sec=times[frame - 1], source_pts=points[frame - 1]))
    contextual_only = not any(start - 0.08 <= r["source_sec"] <= end + 0.08 for r in events)
    serve = label["serve_frame"]
    serve_anchored = (
        type(serve) is int
        and 1 <= serve <= len(times)
        and start - 0.08 <= times[serve - 1] <= end + 0.08
        and serve in {r["frame"] for r in events}
    )
    # Preserve the raw claim in the receipt. Only export a positive, usable
    # serve mark when it is supported inside the candidate interval.
    return dict(
        label,
        evidence_events=events,
        contextual_only=contextual_only,
        serve_claimed=label["serve_present"],
        serve_present=label["serve_present"] and serve_anchored,
        serve_sec=times[serve - 1] if label["serve_present"] and serve_anchored else None,
        serve_unverified=(label["serve_present"] and not serve_anchored)
        or (not label["serve_present"] and serve is not None),
    )


def row(item: dict, record: dict) -> dict:
    media = record["frame_proof"]
    return dict(
        record["label"],
        video_id=item["video_id"],
        source_sha256=item["source_sha256"],
        chunk_id=item["chunk_id"],
        cluster_id=item["cluster_id"],
        timestamps=item["timestamps"],
        split=item["split"],
        review_window=media["interval_seconds"],
        selection_reason=item["selection_reason"],
        original_highlight_score=item["original_highlight_score"],
        visible_strokes_prior=item["original_visible_strokes"],
        audio_streak_proxy=item["audio_streak_proxy"],
        model_tier=record["returned_model"],
        provenance="openai_responses_original_frames",
        review_batch=record["batch"],
        review_reason=record["review_reason"],
        frame_manifest=media["manifest"],
        frames=media["actual_frames"],
        client_request_id=record["client_request_id"],
        request_id=record["request_id"],
        response_id=record["response_id"],
        usage=record["usage"],
        cost_usd=record["cost_nusd"] / reviews.NANO,
    )


def dispute(r: dict) -> tuple[int, list[str]]:
    reasons = []
    scene = r["scene_type"]
    if scene == "uncertain":
        reasons.append("undetermined_scene")
    if r["contextual_only"] or r["serve_unverified"]:
        reasons.append("evidence_outside_target")
    compatible = {"match_play": "point_sequence", "drill": "repeated_exchange", "idle": "no_play"}
    if scene in compatible and r["signal"] != compatible[scene]:
        reasons.append("scene_signal_disagreement")
    if r["confidence"] < 0.87:
        reasons.append("low_confidence")
    if scene == "match_play" and not r["serve_present"] and r["audio_streak_proxy"] >= 9:
        reasons.append("long_unanchored_match_claim")
    weights = (5, 4, 3, 2, 1)
    keys = (
        "undetermined_scene",
        "evidence_outside_target",
        "scene_signal_disagreement",
        "low_confidence",
        "long_unanchored_match_claim",
    )
    return sum(w for k, w in zip(keys, weights, strict=True) if k in reasons), reasons


def run(root: Path, work: Path, locked: dict, *, smoke: bool, workers: int) -> None:
    if (reviews.SOL, reviews.ASTRA) != (SOL, ASTRA):
        raise ValueError("Run with the two explicitly authorized OpenAI model IDs")
    if not 1 <= workers <= 6:
        raise ValueError("Choose one to six review workers")
    cache = work / "openai"
    cache.mkdir(exist_ok=True)
    links = cache / "frame_indexes"
    links.mkdir(exist_ok=True)
    items = {r["chunk_id"]: r for r in locked["items"]}
    if len(items) != locked.get("expected_windows", 100):
        raise ValueError("Frozen scene plan has duplicate or missing windows")
    batch, cap = locked["batch"], locked["cap_nusd"]
    base_indexes = root / v3.V3 / "frame_indexes"
    for sha in {item["source_sha256"] for item in items.values()}:
        source, link = (directory / f"{sha}.json" for directory in (base_indexes, links))
        if source.is_file() and not link.exists():
            link.symlink_to(source.resolve())
    target = root / locked.get("dataset", DATASET)
    bind = {
        "batch": batch,
        "cap_nusd": cap,
        "plan_sha256": reviews._sha(locked),
        "rubric": RUBRIC,
        "credential_ref": KEY_REF,
        "endpoint": reviews.ENDPOINT,
        "dataset": str(target),
    }
    ledger = reviews._Ledger(
        cache,
        target,
        items,
        bind,
        credential_loader=api_key,
        credential_ref=KEY_REF,
        label_decoder=decode,
        row_builder=row,
    )
    failures = {}

    def stage(jobs: list[tuple[str, str, str]]):
        def execute(job):
            chunk, model, reason = job
            with ledger.condition:
                if not ledger.pending((chunk, model)):
                    return None
            item = items[chunk]
            try:
                envelope, proof = request(item, model, cache)
                reviews._submit_review(
                    ledger,
                    item,
                    model,
                    envelope,
                    {
                        "batch": batch,
                        "chunk_id": chunk,
                        "model": model,
                        "item_sha256": reviews._sha(item),
                        "frame_proof": proof,
                        "review_reason": reason,
                    },
                    RUBRIC,
                    "new_scene_label",
                )
            except (reviews.ReviewGap, reviews.BudgetReached) as e:
                return (
                    model,
                    chunk,
                    "budget_stop" if isinstance(e, reviews.BudgetReached) else str(e),
                )
            except BaseException:
                with ledger.condition:
                    ledger.fatal = True
                    ledger.condition.notify_all()
                raise
            return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(execute, jobs):
                if result:
                    model, chunk, failure = result
                    failures[model + "/" + chunk] = failure

    with closing(ledger.connection):
        ordered = list(items)
        if smoke:
            short, long = (
                [k for k in ordered if items[k]["selection_reason"] == reason]
                for reason in ("high_score", "long_exchange")
            )
            ordered = short[: SMOKE_LIMIT // 2] + long[: SMOKE_LIMIT // 2]
        stage([(k, SOL, items[k]["selection_reason"]) for k in ordered])
        rows = v3.jsonl(target)
        primary = [r for r in rows if r["model_tier"] == SOL]
        chosen = []
        if not smoke and locked.get("astra", True):
            eligible = [(r, *dispute(r)) for r in primary]
            eligible.sort(key=lambda t: (-t[1], t[0]["confidence"], t[0]["chunk_id"]))
            chosen = [
                dict(chunk_id=r["chunk_id"], severity=s, reasons=rs) for r, s, rs in eligible if s
            ][:ASTRA_LIMIT]
            astra_path = work / "astra_plan.json"
            if astra_path.exists():
                wanted = {r["chunk_id"] for r in read(astra_path)}
                if not wanted <= {r["chunk_id"] for r in primary}:
                    raise ValueError("Astra plan refers to missing Sol evidence")
                chosen = read(astra_path)
            else:
                save(astra_path, chosen)
            stage([(r["chunk_id"], ASTRA, "+".join(r["reasons"])) for r in chosen])
        final = v3.jsonl(target)
        status = {
            "smoke_only": smoke,
            "planned": {SOL: len(ordered), ASTRA: len(chosen)},
            "completed": dict(Counter(r["model_tier"] for r in final)),
            "failures": failures,
            "dataset_sha256": digest(target),
            "usage": reviews._totals(
                list(ledger.records.values()), ledger.budget_stopped, batch=batch, cap=cap
            ),
        }
        save(work / "review_status.json", status)
        print(
            json.dumps(
                {k: status[k] for k in ("planned", "completed", "failures")}, ensure_ascii=False
            ),
            flush=True,
        )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan", "smoke", "run"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    work = root / features.WORK
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (work / "review.lock").open("a") as mutex:
        flock(mutex, LOCK_EX | LOCK_NB)
        frozen = plan(root, work, v3.load(root))
        print(json.dumps(frozen["selection"], ensure_ascii=False), flush=True)
        if args.phase != "plan":
            run(root, work, frozen, smoke=args.phase == "smoke", workers=args.workers)


if __name__ == "__main__":
    main()
