"""Collect source-timestamped scene evidence with a separate hard cap per stage."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import ROUND_CEILING, Decimal
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import pairwise
from pathlib import Path

from research.tt_cluster_distill.frames import EVIDENCE_PIXELS
from research.tt_full_corpus import reviews as meter
from research.tt_highlights_v1.common import digest, read, save, write_text
from research.tt_scene_v4.review import target_times
from research.tt_scene_v5 import corpus, review
from research.tt_scene_v5_1.diagnose import SESSION, WORK
from research.tt_v3_student.campaign import KEY_REF, api_key
from research.tt_v3_student.corpus import ASTRA, SOL, V3, jsonl, save_jsonl

AUGMENT = "tt_scene_distill_v5_1_augmented"
GOLDEN = "tt_golden_eval_100"
DRILL_SUPPORT = "tt_scene_distill_v5_1_drill_support"
GOLDEN_SUPPLEMENT = "tt_golden_timeline_supplement"
GOLDEN_CONTEXT = "tt_golden_context_review"
AUGMENT_DATA = Path(f"dataset/{AUGMENT}.jsonl")
AUGMENT_INITIAL = WORK / "augmentation_first_30.jsonl"
DRILL_DATA = WORK / "drill_support_observations.jsonl"
GOLDEN_SUPPLEMENT_DATA = WORK / "golden_supplement_observations.jsonl"
GOLDEN_CONTEXT_DATA = WORK / GOLDEN_CONTEXT / "observations.jsonl"
EMBEDDING_RECEIPT = Path("data/embeddings/receipt.json")
EMBEDDING_BASE = EMBEDDING_RECEIPT.with_name("base_receipt.json")
VERSION = "v5_1_observable_scene_and_ball_path_1"
AUGMENT_CAP = 25 * meter.NANO
GOLDEN_CAP = 30 * meter.NANO
SUPPLEMENT_VECTOR_RESERVE = 50_000_000


def bounds(item):
    return item["timestamps"]["start"], item["timestamps"]["end"]


def overlaps(a, b, padding=0.0):
    if a["video_id"] != b["video_id"]:
        return False
    start, end = bounds(a)
    left, right = bounds(b)
    return max(start - padding, left) < min(end + padding, right)


def item_view(item, duration, signal, specification, *, reason, split):
    start, end = bounds(item)
    anchor = signal["first_impact_sec"]
    targets = [anchor] if anchor is not None and start <= anchor <= end else []
    views = {}
    for model, (n, pixels, pad) in specification.items():
        if pixels not in EVIDENCE_PIXELS:
            raise ValueError("Planned review resolution is unsupported by the original decoder")
        left, right = max(0.0, start - pad), min(duration, end + pad)
        times = target_times(left, right, n, targets)
        if any(b - a < 1e-7 for a, b in pairwise(times)):
            times = target_times(left, right, n, [])
        views[model] = dict(
            kind="candidate",
            timestamps={"start": left, "end": right},
            review_pixels=pixels,
            review_sample_times=times,
        )
    return dict(
        item,
        selected=True,
        selection_reason=reason,
        split=split,
        views=views,
        original_highlight_score=None,
        original_visible_strokes=None,
        audio_streak_proxy=signal["burst"],
        local_score=signal["local_score"],
        v4_true_miss=False,
        v4_false_drill=False,
    )


def augmentation_plan(root):
    parent = root / corpus.WORK
    proof = {
        name: digest(parent / name)
        for name in (
            "source_manifest.json",
            "merged_reference.jsonl",
            "candidate_windows.json",
            "window_signals.json",
        )
    }
    filename = root / WORK / "augmentation_plan.json"
    if filename.is_file():
        existing = read(filename)
        if existing["input_sha256"] != proof or existing["rubric"] != VERSION:
            raise ValueError("V5.1 augmentation inputs changed")
        return existing
    manifest = corpus.source_manifest(root)
    reference = jsonl(parent / "merged_reference.jsonl")
    windows = read(parent / "candidate_windows.json")
    signal = read(parent / "window_signals.json")
    settings = {SOL: (18, 768, 3.0), ASTRA: (24, 1024, 5.5)}
    eligible = []
    for key, item in windows.items():
        if item["session_id"] != SESSION or item["kind"] != "candidate":
            continue
        evidence = signal[key]
        if evidence["impact_count"] < 2 or any(overlaps(item, r, 5.5) for r in reference):
            continue
        eligible.append((item, evidence))

    def borderline(s):
        return 1 - abs(s["local_score"] - 0.71)

    clusters = {
        "short_opening_exchange": lambda s: (
            1.7 * borderline(s) + 0.6 * s["pause"] / 8 + 0.6 * s["opposition"] - 0.13 * s["burst"]
        ),
        "reactive_movement_exchange": lambda s: (
            s["opposition"]
            + s["motion_contrast"]
            + min(s["impact_count"], 9) / 12
            + 0.30 * borderline(s)
        ),
        "ambiguous_cadence_exchange": lambda s: (
            1.0 * borderline(s)
            + 0.2 * s["burst"]
            + s["context_density"]
            - 4.0 * (s["rhythm_variance"] or 0.0)
        ),
    }
    queues = {
        name: sorted(eligible, key=lambda entry: (-score(entry[1]), entry[0]["chunk_id"]))
        for name, score in clusters.items()
    }
    chosen = []
    for _ in range(10):
        for name, queue in queues.items():
            for item, signal_row in queue:
                if any(overlaps(item, old, 0.4) for old in chosen):
                    continue
                duration = manifest["sources"][item["video_id"]]["duration"]
                chosen.append(
                    item_view(
                        item, duration, signal_row, settings, reason=name, split="train_support"
                    )
                )
                break
    if len(chosen) != 30:
        raise ValueError(f"Expected 30 disjoint new camera windows, found {len(chosen)}")
    value = dict(
        batch=AUGMENT,
        cap_nusd=AUGMENT_CAP,
        rubric=VERSION,
        eligible=len(eligible),
        input_sha256=proof,
        items=chosen,
    )
    save(filename, value)
    return value


def request(item, model, cache):
    envelope, frame_proof = review.request(item, model, cache)
    fmt = envelope["text"]["format"]
    fmt["name"] = "tt_v5_1_observable_play_evidence"
    schema = fmt["schema"]
    count = len(frame_proof["frame_pts"])
    details = {
        "observed_start_frame": {"type": ["integer", "null"], "minimum": 1, "maximum": count},
        "observed_end_frame": {"type": ["integer", "null"], "minimum": 1, "maximum": count},
        "positioning_summary": {"type": "string"},
        "ball_path_summary": {"type": "string"},
        "outcome_summary": {"type": "string"},
    }
    schema["properties"].update(details)
    schema["required"].extend(details)
    envelope["instructions"] += (
        "\n請以繁體中文各用一句可由影格核對的描述，分別記錄選手站位變化、"
        "可見球路、得分或失誤證據。可見時，以影格編號標示目標窗內觀察到的比賽起、訖。"
        "無法確認的部分填無法判定，未觀察到的起或訖用 null。"
    )
    return envelope, frame_proof


def decode(receipt, item, body):
    result = review.decode(receipt, item, body)
    times = receipt["frame_proof"]["frame_source_sec"]
    start, end = bounds(item)
    for key in ("positioning_summary", "ball_path_summary", "outcome_summary"):
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError("Missing observable play evidence")
    for marker in ("start", "end"):
        key = f"observed_{marker}_frame"
        frame = result[key]
        if frame is not None and (type(frame) is not int or not 1 <= frame <= len(times)):
            raise ValueError("Observable timestamp refers to an unavailable original frame")
        value = times[frame - 1] if frame is not None else None
        result[f"observed_{marker}_sec"] = (
            value if value is not None and start - 0.08 <= value <= end + 0.08 else None
        )
    first, last = result["observed_start_sec"], result["observed_end_sec"]
    if first is not None and last is not None and first > last:
        raise ValueError("Play evidence is in reverse order")
    return result


def row(item, record):
    return review.row(item, record) | {"candidate_slice": item.get("candidate_slice")}


def nanodollars(value):
    return int((Decimal(str(value)) * meter.NANO).to_integral_value(rounding=ROUND_CEILING))


def stage_rows(root, batch, data):
    receipt = read(root / WORK / batch / "stage_result.json")
    if receipt["dataset_sha256"] != digest(data):
        raise ValueError(f"{batch} dataset differs from its review receipt")
    rows = jsonl(data)
    by_model = Counter(row["model_tier"] for row in rows)
    if by_model != {
        model: counts.get("completed", 0) for model, counts in receipt["receipts"].items()
    }:
        raise ValueError(f"{batch} result count differs from its review receipt")
    return rows


def augmentation_raw(root):
    original = root / AUGMENT_INITIAL
    return original if original.is_file() else root / AUGMENT_DATA


def finalize_augmentation(root):
    destination = root / AUGMENT_DATA
    original = augmentation_raw(root)
    initial = stage_rows(root, AUGMENT, original)
    additional = stage_rows(root, DRILL_SUPPORT, root / DRILL_DATA)
    rows = initial + additional
    keys = {(row["chunk_id"], row["model_tier"]) for row in rows}
    if len(keys) != len(rows) or len(keys) != 2 * len({chunk for chunk, _ in keys}):
        raise ValueError("The augmentation dataset requires distinct Sol/Astra pairs")
    if original == destination:
        write_text(root / AUGMENT_INITIAL, original.read_text(encoding="utf-8"))
        if digest(root / AUGMENT_INITIAL) != digest(original):
            raise ValueError("The initial augmentation copy failed its checksum")
    save_jsonl(destination, rows)
    summary = {"clips": len(keys) // 2, "labels": len(rows), "sha256": digest(destination)}
    save(root / WORK / "augmentation_receipt.json", summary)
    return summary


def stage_cap(root, batch):
    if batch in (AUGMENT, GOLDEN):
        return {AUGMENT: AUGMENT_CAP, GOLDEN: GOLDEN_CAP}[batch]
    previous = {
        DRILL_SUPPORT: AUGMENT,
        GOLDEN_SUPPLEMENT: GOLDEN,
        GOLDEN_CONTEXT: GOLDEN_SUPPLEMENT,
    }[batch]
    stage = root / WORK / previous
    cap = stage_cap(root, previous)
    proof = read(stage / "stage_result.json")["usage"]
    current = meter.usage_summary(stage, batch=previous, cap=cap, models=(SOL, ASTRA))
    if proof != current or current["active_reserved_count"]:
        raise ValueError("Previous review spending must be settled before extending a campaign")
    used = nanodollars(current["spend_upper_usd"])
    if batch == GOLDEN_SUPPLEMENT:
        baseline = root / EMBEDDING_BASE
        embedding = read(baseline if baseline.is_file() else root / EMBEDDING_RECEIPT)
        used += nanodollars(embedding["spent_usd"]) + nanodollars(embedding["held_usd"])
        used += SUPPLEMENT_VECTOR_RESERVE
    if used >= cap:
        raise ValueError("The authorized stage has no supplementary budget")
    return cap - used


def run(
    root,
    locked,
    target,
    workers,
    *,
    draw=None,
    request_builder=request,
    label_decoder=decode,
    row_builder=row,
):
    batch, cap = locked["batch"], locked["cap_nusd"]
    work = root / WORK / batch
    if (
        (batch == AUGMENT and (root / AUGMENT_INITIAL).exists())
        or (batch == GOLDEN and (root / EMBEDDING_RECEIPT).exists())
        or (batch == GOLDEN_SUPPLEMENT and (root / WORK / f"{GOLDEN_CONTEXT}_plan.json").exists())
    ):
        raise ValueError("The initial review campaign has been sealed for combined export")
    if (
        not 1 <= workers <= 6
        or stage_cap(root, batch) != cap
        or (meter.SOL, meter.ASTRA) != (SOL, ASTRA)
    ):
        raise ValueError("Review requires exact OpenAI model IDs and the campaign's cap")
    if meter.ENDPOINT != "https://api.openai.com/v1/responses":
        raise ValueError("Direct OpenAI Responses API is required")
    index = work / "frame_indexes"
    index.mkdir(exist_ok=True, parents=True)
    items = {r["chunk_id"]: r for r in locked["items"]}
    if len(items) != len(locked["items"]):
        raise ValueError("Review plan must have distinct original windows")
    data = root / target
    data.parent.mkdir(exist_ok=True, parents=True)
    jobs = [(item, model) for item in items.values() for model in item["views"]]
    for sha in {r["source_sha256"] for r in items.values()}:
        existing = root / V3 / "frame_indexes" / (sha + ".json")
        alias = index / existing.name
        if existing.is_file() and not alias.exists():
            alias.symlink_to(existing.resolve())
    binding = dict(
        batch=batch,
        cap_nusd=cap,
        plan_sha256=meter._sha(locked),
        rubric=locked["rubric"],
        credential_ref=KEY_REF,
        endpoint=meter.ENDPOINT,
        dataset=str(data),
    )
    if "max_output_tokens" in locked:
        binding["max_output_tokens"] = locked["max_output_tokens"]
    ledger = meter._Ledger(
        work,
        data,
        items,
        binding,
        credential_loader=api_key,
        credential_ref=KEY_REF,
        label_decoder=label_decoder,
        row_builder=row_builder,
    )

    def dispatch(job):
        item, model = job
        chunk = item["chunk_id"]
        try:
            with ledger.condition:
                if not ledger.pending((chunk, model)):
                    return None
                ledger.check_dispatch(model)
            payload, proof = request_builder(item, model, work)
            meter._submit_review(
                ledger,
                item,
                model,
                payload,
                dict(
                    batch=batch,
                    chunk_id=chunk,
                    model=model,
                    item_sha256=meter._sha(item),
                    frame_proof=proof,
                    review_reason=item["selection_reason"],
                ),
                locked["rubric"],
                batch,
            )
        except (meter.ReviewGap, meter.BudgetReached) as exc:
            return {"chunk_id": chunk, "model": model, "status": str(exc) or "budget_stop"}
        except BaseException:
            with ledger.condition:
                ledger.fatal = True
                ledger.condition.notify_all()
            raise
        return None

    gaps = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rounds = (jobs,) if draw is None else draw(jobs, ledger)
            for batch_jobs in rounds:
                for gap in pool.map(dispatch, batch_jobs):
                    if gap is not None:
                        gaps.append(gap)
    finally:
        with closing(ledger.connection):
            by_model = defaultdict(Counter)
            for record in ledger.records.values():
                by_model[record["model"]][record["status"]] += 1
            info = dict(
                usage=meter._totals(
                    list(ledger.records.values()), ledger.budget_stopped, batch=batch, cap=cap
                ),
                planned=dict(Counter(model for _, model in jobs)),
                receipts=dict(by_model),
                provider_stop=ledger.provider_stop,
                gaps=gaps,
                dataset_sha256=digest(data),
            )
            save(work / "stage_result.json", info)
            print(
                json.dumps({name: info[name] for name in ("planned", "receipts", "provider_stop")}),
                flush=True,
            )
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan-augmentation", "augment", "finalize-augmentation"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    with (root / WORK / "augmentation.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.phase == "finalize-augmentation":
            print(finalize_augmentation(root), flush=True)
            return
        plan = augmentation_plan(root)
        print(dict(Counter(row["selection_reason"] for row in plan["items"])), flush=True)
        if args.phase == "augment":
            run(root, plan, AUGMENT_DATA, args.workers)


if __name__ == "__main__":
    main()
