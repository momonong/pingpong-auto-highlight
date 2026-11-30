"""Evidence-backed visual labels and the isolated V3 OpenAI spend ledger."""

import base64
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
import uuid
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Condition, Lock

import requests

from research.tt_cluster_distill import labeling as prior
from research.tt_highlights_v1.common import ASTRA, SOL, digest, now, read, save
from research.tt_highlights_v1.judge import ENDPOINT, KEY_REF, NANO, RATES, read_api_key

BATCH = "tt_full_corpus_v3"
RUBRIC = "tt_cluster_distill_v1_score_anchors"
PROMPT_VERSION = "v3_observable_evidence_1"
CAP = 70 * NANO
INPUT_PAD = 1024
SHORT_CONTEXT = 272_000
STAGES = {SOL: "sol", ASTRA: "astra"}
FRAME_COUNTS = {SOL: 8, ASTRA: 12}
TRAJECTORY_FOCUS = "hard_negative_trajectory"
TRAJECTORY_FAULTS = ("serve_fault", "net_error", "out_of_bounds", "missed_return")
MAX_OUTPUT = {SOL: 4_096, ASTRA: 8_192}
JOURNAL = "review_ledger.sqlite3"
BINDING = "review_batch.json"
EXPANSION = "priority_expansion.json"
LEGACY_DATASET = "tt_clustering_distill_v1.jsonl"
BLIND_POINT_MAX_DISTANCE = 0.10
PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing"
CREDIT_EXHAUSTION = frozenset({"insufficient_quota", "credit_balance_exhausted"})

EVIDENCE_PROMPT = (
    "brief_reason 請以一句繁體中文寫出評分或判定的直接可見理由。"
    "證據須能按影格時間回看，優先寫雙方站位、移動方向、手部動作、可見擊球與攻防轉換。"
    "只數可見擊球。無法確認擊球、落點、得分方或死球時刻時明寫不確定。"
    "is_rally 為 false 時兩個起訖秒數皆填 null。"
)
CENTER_PROMPT = (
    "定點活動和整段是否含有主桌回合分開判定。"
    "若前後影格出現活動，但定點影格仍在撿球、等候、準備或無法判明，"
    "不要把附近回合判成定點正在打球。evidence_events 必須包含 target_frame，"
    "描述該幀可見動作或為何看不清。"
)

_json = prior._encoded_json
_count = prior._count
ReviewGap = prior.ReviewGap
BudgetReached = prior.BudgetReached


def _sha(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _remaining_priority(plan):
    return {
        item["chunk_id"]: item["sample_priority"]
        for item in plan["items"]
        if item["kind"] == "candidate"
        and not item["selected"]
        and item.get("sample_priority") in {"high_prior_yield", "low_local_boundary"}
    }


def review_items(plan, work, dataset):
    items = prior._plan_items(plan)
    marker = work / EXPANSION
    if not marker.exists():
        return items
    ext = read(marker)
    if ext["plan_sha256"] != _sha(plan) or ext["chunk_ids"] != sorted(_remaining_priority(plan)):
        raise ValueError("Priority expansion differs from the frozen plan and eligibility rule")
    with dataset.open("rb") as labels:
        prefix = hashlib.sha256()
        remaining = ext["primary_dataset_bytes"]
        if not 0 < remaining <= dataset.stat().st_size:
            raise ValueError("The primary dataset prefix is missing")
        while remaining:
            block = labels.read(min(1 << 20, remaining))
            if not block:
                raise ValueError("The primary dataset ended during verification")
            prefix.update(block)
            remaining -= len(block)
        if prefix.hexdigest() != ext["primary_dataset_sha256"]:
            raise ValueError("The primary dataset prefix changed")
    for chunk in ext["chunk_ids"]:
        items[chunk].update(selected=True, label_scope="priority_expansion")
    return items


def prepare_priority_expansion(plan, work, dataset):
    """Freeze one census of the remaining two priority strata under the same review ledger."""
    marker = work / EXPANSION
    if marker.exists():
        review_items(plan, work, dataset)
        return read(marker)
    baseline = read(work / "completion.json")
    if (
        baseline["phase"] != "finished"
        or baseline["gaps"]
        or baseline["usage"]["budget_stop"]
        or baseline["usage"]["held_usd"]
        or baseline["report"]["spot_counts"]["high"] >= 8
        or digest(dataset) != baseline["dataset_sha256"]
        or digest(work / "plan.json") != baseline["plan_sha256"]
        or read(work / BINDING)["plan_sha256"] != _sha(plan)
    ):
        raise ValueError(
            "Priority expansion requires a reconciled primary run with a high-band shortfall"
        )
    selected = _remaining_priority(plan)
    if not selected:
        raise ValueError("No remaining high-yield or boundary candidates")
    extension = dict(
        frozen_at=now(),
        plan_sha256=_sha(plan),
        chunk_ids=sorted(selected),
        counts=dict(Counter(selected.values())),
        primary_high_count=baseline["report"]["spot_counts"]["high"],
        primary_dataset_bytes=dataset.stat().st_size,
        primary_dataset_sha256=baseline["dataset_sha256"],
        primary_spent_usd=baseline["usage"]["spent_usd"],
    )
    save(work / "primary_completion.json", baseline)
    save(marker, extension)
    return extension


def _item_key(record):
    return record["chunk_id"], record["model"]


def _uint(value):
    if type(value) is not int or value < 0:
        raise ValueError("Token usage requires a nonnegative integer")
    return value


def _details(obj, key):
    value = obj.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Invalid token usage details")
    return value


def _meter_cost(model, usage):
    """Return observed spend and a conservative committed amount in nanodollars."""
    ordinary, cache_read, write30, write12, output = RATES[model]
    input_tokens = _uint(usage["input_tokens"])
    output_tokens = _uint(usage["output_tokens"])
    if not 0 < input_tokens < SHORT_CONTEXT:
        raise ValueError("Short-context input token requirement")
    if "total_tokens" in usage and _uint(usage["total_tokens"]) != input_tokens + output_tokens:
        raise ValueError("Inconsistent total_tokens")
    output_details = _details(usage, "output_tokens_details")
    if _uint(output_details.get("reasoning_tokens", 0)) > output_tokens:
        raise ValueError("Inconsistent reasoning token count")
    cache = _details(usage, "input_tokens_details")
    durations = _details(cache, "cache_write_tokens_details")
    cached = _uint(cache.get("cached_tokens", 0))
    written = _uint(cache.get("cache_write_tokens", 0))
    short = _uint(durations.get("ttl_30m_tokens", 0))
    long = _uint(durations.get("ttl_12h_tokens", 0))
    if cached + written > input_tokens or short + long > written:
        raise ValueError("Inconsistent cache token count")
    unclassified = written - short - long
    ordinary_tokens = input_tokens - cached - written
    observed = (
        ordinary_tokens * ordinary
        + cached * cache_read
        + long * write12
        + (short + unclassified) * write30
        + output_tokens * output
    )
    upper = observed + unclassified * (write12 - write30)
    if "cache_write_tokens" not in cache:
        upper += ordinary_tokens * (write12 - ordinary)
    return observed, upper


def _frame_inputs(item, model, work):
    """Validate against the original PTS cache and preserve the request's frame proof."""
    inputs, minimal = prior._build(item, model, work)
    count = item.get("review_frame_count", FRAME_COUNTS[model])
    manifest = Path("frames") / item["chunk_id"] / str(count) / "frames.json"
    proof = read(work / manifest)
    if (
        proof["source_sha256"] != item["source_sha256"]
        or proof["interval_seconds"] != item["timestamps"]
        or proof["is_complete"] is not True
        or any(proof[key] != value for key, value in minimal.items())
        or len(set(proof["frame_indices"])) != count
        or len(set(proof["frame_pts"])) != count
    ):
        raise ValueError("Frame proof does not match verified inputs")
    return inputs, dict(proof, manifest=str(manifest))


def _request_inputs(legacy, item, model):
    instructions = legacy["instructions"] + "\n" + EVIDENCE_PROMPT
    if model == ASTRA:
        count = item.get("review_frame_count", FRAME_COUNTS[model])
        instructions += f"\n請獨立判讀這組 {count} 幀，逐一核對可見的攻防變化。"
    if item["kind"] == "control":
        instructions += "\n" + CENTER_PROMPT
    if item.get("review_focus") in {"hard_negative", "hard_negative_dense"}:
        instructions += (
            "\n若動作看似猛烈但有效回合極短或已結束，說明可見的時間點或扣分原因。"
            "只有影格可明確核對時，才用 serve_fault、net_error 或 out_of_bounds 標籤"
            + chr(0xFF1B)
            + "出球或死球不清楚時，指出限制並沿用同一評分尺度。"
        )
    if item.get("review_focus") == "hard_negative_dense":
        instructions += (
            "\n首末影格提供整段情境，中間影格密集取自一個短暫動作。"
            "請用相鄰影格核對主桌的短促揮拍與後續動作，辨別空揮、未完成回球或已落地的球。"
            "只有相鄰影格能核對漏接時才加 missed_return。"
            "每一項可見事件須指向實際影格。不能辨認球時可以填不確定。"
        )
    fmt = legacy["text"]["format"]
    blueprint = fmt["schema"]
    schema = dict(
        blueprint,
        properties={**blueprint["properties"], "brief_reason": {"type": "string"}},
        required=[*blueprint["required"], "brief_reason"],
    )
    if item.get("review_focus") == TRAJECTORY_FOCUS:
        instructions += (
            "\n首末兩幀保留場景，中間為高速取樣的原始影格。請核對主桌球體在短暫"
            "攻防前後的實際位置和觸球結果。只有看清同一顆球及事件前後的軌跡或落點，"
            "足以確認下網、出台、發球失誤或確實漏接，才選 fault_evidence.kind。"
            "畫面只有球員收拍、跑動、彎身或白色疑影都應填 null。"
            "正常致勝球、或不能確認來球在有效範圍的追球，都不當作漏接。"
            "要確認失誤，必須把兩張能對照球體及結果的高速影格也逐一寫進 evidence_events。"
            "可辨拍數填 visible_strokes，整段評分仍使用原本 rubric。"
        )
        position = {
            "type": ["integer", "null"],
            "minimum": 2,
            "maximum": item["review_frame_count"] - 1,
        }
        schema["properties"]["fault_evidence"] = prior.object_schema(
            {
                "kind": {"type": ["string", "null"], "enum": [*TRAJECTORY_FAULTS, None]},
                "before_frame": position,
                "after_frame": position,
                "observation": {"type": "string"},
            }
        )
        schema["required"].append("fault_evidence")
    return dict(
        legacy,
        instructions=instructions,
        truncation="disabled",
        text={"format": dict(fmt, name="table_tennis_corpus_review", schema=schema)},
    )


def _payload(inputs, model, *, max_output=None):
    limit = MAX_OUTPUT[model] if max_output is None else max_output
    return dict(inputs, max_output_tokens=limit, service_tier="default", store=False)


def _center_evidence(item, label, frame):
    position = frame.get("point_frame_position")
    frame_sec = frame.get("point_frame_source_sec")
    if (
        position is None
        or frame_sec is None
        or abs(frame_sec - item["point_sec"]) > BLIND_POINT_MAX_DISTANCE
    ):
        return None
    return next((event for event in label["evidence_events"] if event["frame"] == position), None)


def _blind_point(item, label, frame):
    if item["kind"] != "control":
        return None, "not_applicable"
    if item.get("in_candidate") is True:
        return False, "in_candidate"
    if item.get("in_candidate") is not False:
        return None, "candidate_membership_unknown"
    if label["target_is_rally"] is None:
        return None, "uncertain"
    if _center_evidence(item, label, frame) is None:
        return None, "missing_point_evidence"
    if label["target_is_rally"] is False:
        return False, "not_rally_at_point"
    return True, "hit"


def _row(item, record):
    proof, model = record["frame_proof"], record["model"]
    label = dict(record["label"])
    if not label["is_rally"]:
        label.update(precise_start_sec=None, precise_end_sec=None)
    row = prior._row(
        dict(
            record,
            item=item,
            label=label,
            frame_indices=proof["frame_indices"],
            frame_source_sec=proof["frame_source_sec"],
            frame_sha256=proof["sha256"],
            usage=record.get("usage"),
            cost_nusd=record.get("cost_nusd", 0),
        )
    )
    for key in ("sample_stratum", "inclusion_probability", "in_candidate", "label_scope"):
        row[key] = item.get(key)
    row.update(
        source_sha256=item["source_sha256"],
        local_features=item["features_vector"],
        origin=record["origin"],
        billing_origin=(
            "historical"
            if record["origin"] == "reused"
            else ("v3" if record["batch"] == BATCH else record["batch"])
        ),
        historical_usage=record.get("historical_usage"),
        historical_cost_usd=(
            record["historical_cost_nusd"] / NANO if record["origin"] == "reused" else None
        ),
        brief_reason=label.get("brief_reason", label["evidence_summary"]),
        review_batch=record["batch"],
        rubric=RUBRIC,
        review_stage=STAGES[model],
        frame_pts=proof["frame_pts"],
        frame_time_base=proof["frame_time_base"],
        frame_manifest=proof["manifest"],
        astra_eligibility=record.get("astra_eligibility", []),
        historical_only=record.get("historical_only", False),
        provenance={
            "endpoint": ENDPOINT,
            "source_batch": prior.BATCH if record["origin"] == "reused" else BATCH,
            "journal": JOURNAL,
            "journal_record_id": record["client_request_id"],
            "source_receipt_sha256": record.get("historical_receipt_sha256"),
            "request_sha256": record["request_sha256"],
            "prompt_version": (
                None
                if record["origin"] == "reused"
                else record.get("prompt_version", PROMPT_VERSION)
            ),
            "token_count_request_id": record.get("token_count_request_id"),
        },
    )
    if proof.get("dense_review_seconds") is not None:
        row["dense_review_seconds"] = proof["dense_review_seconds"]
    if item.get("review_focus") == TRAJECTORY_FOCUS:
        row["fault_evidence"] = label["fault_evidence"]
        row["review_pixels"] = proof["review_pixels"]
    if item["kind"] == "control":
        point_position = proof.get("point_frame_position")
        center = _center_evidence(item, label, proof)
        point_sec = item["point_sec"]
        point_frame_sec = proof.get("point_frame_source_sec")
        start, end = label["precise_start_sec"], label["precise_end_sec"]
        hit, status = _blind_point(item, label, proof)
        row.update(
            blind_point_hit=hit,
            blind_point_status=status,
            model_target_is_rally=label["target_is_rally"],
            model_center_activity=label["center_activity"],
            target_is_rally=label["target_is_rally"] if center is not None else None,
            center_activity=label["center_activity"] if center is not None else "unclear",
            point_activity=label["center_activity"] if center is not None else "unclear",
            point_frame_position=point_position,
            point_frame_index=proof.get("point_frame_index"),
            point_frame_source_sec=point_frame_sec,
            point_frame_distance_sec=proof.get("point_frame_distance_sec"),
            point_evidence=(
                dict(center, pts=proof["frame_pts"][point_position - 1])
                if center is not None
                else None
            ),
            point_in_precise_interval=(
                start <= point_sec < end if start is not None and end is not None else None
            ),
        )
    return row


def _historical_index(previous_work, dataset):
    binding = previous_work / "labeling_batch.json"
    if not binding.exists():
        if (previous_work / prior.JOURNAL).exists():
            raise RuntimeError("Historical review receipts have no batch binding")
        return {}
    history = read(binding)
    previous_dataset = Path(history["dataset"]).resolve()
    if history["batch"] != prior.BATCH or previous_dataset.name != LEGACY_DATASET:
        raise RuntimeError("Historical review binding is incompatible")
    if previous_dataset == dataset or (dataset.exists() and previous_dataset.samefile(dataset)):
        raise RuntimeError("V3 dataset aliases the historical dataset")
    with previous_dataset.open() as inp:
        rows = {}
        for line in inp:
            row = json.loads(line)
            key = row["chunk_id"], row["model_tier"]
            if key in rows:
                raise RuntimeError("Duplicate historical labels")
            rows[key] = row
    return rows


def _reuse(historical, previous_work, item, model, legacy, proof):
    row = historical.get((item["chunk_id"], model))
    if row is None:
        return None, None
    try:
        raw_path = (
            previous_work / prior.JOURNAL / (str(uuid.UUID(row["client_request_id"])) + ".json")
        )
        raw = raw_path.read_bytes()
        previous = json.loads(raw)
        if (
            previous["batch"] != prior.BATCH
            or previous["status"] != "completed"
            or previous["model"] != model
            or previous["endpoint"] != ENDPOINT
            or previous["http_status"] != 200
            or previous["request_sha256"] != _sha(_payload(legacy, model))
            or any(
                previous["item"].get(key) != item.get(key)
                for key in ("source_sha256", "chunk_id", "timestamps", "kind", "point_sec")
            )
            or any(
                previous[record_key] != proof[frame_key]
                for record_key, frame_key in (
                    ("frame_sha256", "sha256"),
                    ("frame_indices", "frame_indices"),
                    ("frame_source_sec", "frame_source_sec"),
                )
            )
            or prior._row(previous) != row
        ):
            return None, "historical_evidence_mismatch"
        response = json.loads(base64.b64decode(previous["response_body_b64"], validate=True))
        validated = prior.Ledger._finish_ok(previous, response)
        if (
            validated["status"] != "completed"
            or validated["label"] != previous["label"]
            or validated["usage"] != previous["usage"]
            or validated["cost_nusd"] != previous["cost_nusd"]
            or response.get("id") != previous["response_id"]
        ):
            return None, "historical_response_mismatch"
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return None, "historical_receipt_unreadable"
    return dict(
        batch=BATCH,
        chunk_id=item["chunk_id"],
        model=model,
        origin="reused",
        status="completed",
        request_id=previous["request_id"],
        response_id=previous["response_id"],
        client_request_id=previous["client_request_id"],
        request_sha256=previous["request_sha256"],
        token_count_request_id=previous.get("token_count_request_id"),
        historical_receipt_sha256=hashlib.sha256(raw).hexdigest(),
        response_body_b64=previous["response_body_b64"],
        historical_usage=previous["usage"],
        historical_cost_nusd=previous["cost_nusd"],
        frame_proof=proof,
        label=previous["label"],
        budget_nusd=0,
        reserved_nusd=0,
    ), None


def _trajectory_fault(label, proof):
    fault = label["fault_evidence"]
    kind = fault["kind"]
    first, last = fault["before_frame"], fault["after_frame"]
    if not prior._text(fault["observation"]):
        raise ValueError("Missing fault observation")
    if kind is None:
        if first is not None or last is not None:
            raise ValueError("An unconfirmed fault cannot claim frame support")
        return
    times = proof["frame_source_sec"]
    citations = {entry["frame"] for entry in label["evidence_events"]}
    if (
        kind not in TRAJECTORY_FAULTS
        or type(first) is not int
        or type(last) is not int
        or not 2 <= first < last < len(times)
        or not {first, last} <= citations
        or not 0 < times[last - 1] - times[first - 1] <= 0.85
    ):
        raise ValueError("Fault requires two valid, nearby event citations")
    fault["source_seconds"] = [times[first - 1], times[last - 1]]
    fault["source_pts"] = [proof["frame_pts"][first - 1], proof["frame_pts"][last - 1]]
    label["rally_type"] = "失誤"
    label["tags"] = sorted({*label["tags"], kind})


def _finish(record, item, *, label_decoder=None):
    if record.get("http_status") is None:
        return dict(record, status="unknown")
    try:
        body = json.loads(base64.b64decode(record["response_body_b64"], validate=True))
    except (ValueError, TypeError):
        body = None
    code = prior._error_code(body)
    if record["http_status"] != 200:
        recognizable_rejection = (
            record["http_status"] in prior.REJECTED
            and bool(record.get("request_id"))
            and isinstance(body, dict)
            and isinstance(body.get("error"), dict)
            and bool(body["error"])
        )
        retry = (
            recognizable_rejection
            and record["http_status"] == 429
            and code == "rate_limit_exceeded"
        )
        return dict(
            record,
            error_code=code,
            status="rejected" if recognizable_rejection else "unknown",
            retryable=retry,
            budget_nusd=0 if recognizable_rejection else record["reserved_nusd"],
        )
    if (
        not isinstance(body, dict)
        or not prior._text(body.get("id"))
        or not prior._text(record.get("request_id"))
        or body.get("model") != record["model"]
        or body.get("service_tier") not in ("default", "standard")
    ):
        return dict(
            record, status="unknown", error_code="response_identity_mismatch", meter_fault=True
        )
    usage = body.get("usage")
    try:
        observed, upper = _meter_cost(record["model"], usage)
    except (AttributeError, KeyError, TypeError, ValueError):
        return dict(record, status="unknown", error_code="unusable_usage", meter_fault=True)
    record = dict(
        record,
        response_id=body["id"],
        returned_model=body["model"],
        service_tier=body["service_tier"],
        response_status=body.get("status"),
        usage=usage,
        cost_nusd=observed,
        budget_nusd=upper,
    )
    if (
        usage["input_tokens"] > record["input_token_bound"]
        or usage["output_tokens"] > record["max_output_tokens"]
        or upper > record["reserved_nusd"]
    ):
        record.update(meter_fault=True, budget_nusd=max(upper, record["reserved_nusd"]))
    if body.get("status") != "completed":
        return dict(record, status="incomplete", error_code="response_not_completed")
    try:
        if label_decoder is not None:
            label = label_decoder(record, item, body)
        else:
            proof = record["frame_proof"]
            label = prior._decode(
                dict(
                    record,
                    item=item,
                    frame_indices=proof["frame_indices"],
                    frame_source_sec=proof["frame_source_sec"],
                ),
                body,
            )
            if not prior._text(label.get("brief_reason")):
                raise ValueError("Missing brief_reason")
            if item.get("review_focus") == TRAJECTORY_FOCUS:
                _trajectory_fault(label, proof)
    except (AttributeError, KeyError, TypeError, ValueError):
        return dict(record, status="invalid_label", error_code="unusable_label")
    return dict(record, status="completed", label=label)


def _totals(records, budget_stop=False, *, batch=BATCH, cap=CAP, models=None):
    new = [r for r in records if r["origin"] == "new"]
    reused = [r for r in records if r["origin"] == "reused"]
    model_names = STAGES if models is None else models

    def model_usage(group, usage_key, cost_key):
        out = {}
        for model in model_names:
            selected = [r for r in group if r["model"] == model and cost_key in r]
            out[model] = {
                "calls": len(selected),
                "input_tokens": sum(r[usage_key]["input_tokens"] for r in selected),
                "output_tokens": sum(r[usage_key]["output_tokens"] for r in selected),
                "cached_input_tokens": sum(
                    (r[usage_key].get("input_tokens_details") or {}).get("cached_tokens", 0)
                    for r in selected
                ),
                "cost_usd": sum(r[cost_key] for r in selected) / NANO,
            }
        return out

    spent = sum(r.get("cost_nusd", 0) for r in new)
    upper = sum(r["budget_nusd"] for r in new)
    uncertain = [r for r in new if r["status"] == "unknown"]
    unsettled = [r for r in new if r["status"] in {"reserved", "received"}]
    unknown_held = sum(r["budget_nusd"] for r in uncertain)
    active_held = sum(r["budget_nusd"] for r in unsettled)
    return {
        "batch": batch,
        "currency": "USD",
        "cap_usd": cap / NANO,
        "spent_usd": spent / NANO,
        "held_usd": (upper - spent) / NANO,
        "unknown_count": len(uncertain),
        "unknown_held_usd": unknown_held / NANO,
        "active_reserved_count": len(unsettled),
        "active_reserved_usd": active_held / NANO,
        "metering_uncertainty_usd": (upper - spent - unknown_held - active_held) / NANO,
        "remaining_usd": max(0, cap - upper) / NANO,
        "spend_upper_usd": upper / NANO,
        "peak_reserved_usd": max((r.get("total_reserved_nusd", 0) for r in new), default=0) / NANO,
        "by_model": model_usage(new, "usage", "cost_nusd"),
        "historical_by_model": model_usage(reused, "historical_usage", "historical_cost_nusd"),
        "historical_cost_usd": sum(r["historical_cost_nusd"] for r in reused) / NANO,
        "reused_count": len(reused),
        "meter_fault": any(r.get("meter_fault") for r in new),
        "budget_stop": budget_stop or upper >= cap or any(r.get("meter_fault") for r in new),
        "receipt_statuses": dict(Counter(r["status"] for r in new)),
        "endpoint": ENDPOINT,
        "price_source": PRICE_SOURCE,
    }


def _load_records(connection):
    records = []
    for client_id, data in connection.execute("SELECT id, data FROM receipts ORDER BY seq"):
        record = json.loads(data)
        if record["client_request_id"] != client_id:
            raise RuntimeError("V3 journal record ID differs from its indexed ID")
        records.append(record)
    return records


def usage_summary(work: Path, *, batch=BATCH, cap=CAP, models=None) -> dict:
    """Read only the V3 ledger, including unresolved billing holds."""
    work = Path(work)
    path = work / JOURNAL
    marker = work / BINDING
    if not marker.exists():
        return _totals([], batch=batch, cap=cap, models=models)
    if not path.exists():
        raise RuntimeError("V3 billing ledger is missing")
    expected = read(marker)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        binding = connection.execute("SELECT data FROM state WHERE key = 'binding'").fetchone()
        if (
            not binding
            or json.loads(binding[0]) != expected
            or expected["batch"] != batch
            or expected["cap_nusd"] != cap
        ):
            raise RuntimeError("Invalid V3 billing ledger binding")
        records = _load_records(connection)
        budget_stop = connection.execute("SELECT 1 FROM state WHERE key = 'budget_stop'").fetchone()
    if any(record["batch"] != batch for record in records):
        raise RuntimeError("Invalid V3 billing ledger identity")
    return _totals(records, bool(budget_stop), batch=batch, cap=cap, models=models)


class _Ledger:
    def __init__(
        self,
        work,
        dataset,
        items,
        binding,
        *,
        credential_loader=None,
        credential_ref=KEY_REF,
        label_decoder=None,
        row_builder=None,
    ):
        self.work, self.dataset, self.items = work, dataset, items
        self.path = work / JOURNAL
        marker = work / BINDING
        self.batch = binding.get("batch", BATCH)
        self.cap = _uint(binding.get("cap_nusd", CAP))
        self.max_output = MAX_OUTPUT | binding.get("max_output_tokens", {})
        if self.max_output.keys() != MAX_OUTPUT.keys() or any(
            not 0 < _uint(limit) <= MAX_OUTPUT[model] for model, limit in self.max_output.items()
        ):
            raise ValueError("Invalid review output token bounds")
        self.credential_loader = credential_loader
        self.credential_ref = credential_ref
        self.label_decoder = label_decoder
        self.row_builder = row_builder or _row
        self.condition = Condition()
        self.active = set()
        self.projected = set()
        self.by_key = defaultdict(list)
        self.key_lock = Lock()
        self.secret = None
        self.key_unavailable = False
        self.provider_stop = None
        self.fatal = False
        if marker.exists() and (read(marker) != binding or not self.path.is_file()):
            raise RuntimeError("V3 review binding changed or its journal is missing")
        if not self.path.exists() and dataset.is_file() and dataset.stat().st_size:
            raise RuntimeError("V3 review binding cannot adopt a pre-existing dataset")
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        try:
            self.connection.execute("PRAGMA synchronous=FULL")
            if marker.exists():
                try:
                    existing = self.connection.execute(
                        "SELECT data FROM state WHERE key = 'binding'"
                    ).fetchone()
                    self.connection.execute("SELECT id FROM receipts LIMIT 0")
                except sqlite3.Error as exc:
                    raise RuntimeError("V3 review binding has lost its journal tables") from exc
                if existing is None or json.loads(existing[0]) != binding:
                    raise RuntimeError("V3 review binding differs from the journal")
            with self.connection:
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, data TEXT NOT NULL)"
                )
                self.connection.execute(
                    "CREATE TABLE IF NOT EXISTS receipts (seq INTEGER PRIMARY KEY, "
                    "id TEXT NOT NULL UNIQUE, data TEXT NOT NULL)"
                )
                saved = self.connection.execute(
                    "SELECT data FROM state WHERE key = 'binding'"
                ).fetchone()
                if saved is None:
                    self.connection.execute(
                        "INSERT INTO state VALUES ('binding', ?)", (_json(binding).decode(),)
                    )
                elif json.loads(saved[0]) != binding:
                    raise RuntimeError("V3 review binding differs from the journal")
            if not marker.exists():
                save(marker, binding)
            self.budget_stopped = bool(
                self.connection.execute("SELECT 1 FROM state WHERE key = 'budget_stop'").fetchone()
            )
            self.records = {r["client_request_id"]: r for r in _load_records(self.connection)}
            self.committed = 0
            for record in self.records.values():
                self._validate(record)
                self.committed += record["budget_nusd"]
                self.by_key[_item_key(record)].append(record["client_request_id"])
            for ids in self.by_key.values():
                if sum(not self.records[i].get("retryable") for i in ids) > 1:
                    raise RuntimeError("Duplicate unresolved or completed request in V3 ledger")
            self._read_projection()
            for original in list(self.records.values()):
                record = original
                if record["status"] == "received":
                    record = self.finish(record)
                elif record["status"] == "reserved":
                    record = dict(
                        record, status="unknown", error_code="interrupted_after_reservation"
                    )
                if record != original:
                    self.put(record)
                if record["status"] == "completed":
                    self.append(record)
                if record.get("error_code") in CREDIT_EXHAUSTION:
                    self.provider_stop = record["error_code"]
            with self.condition:
                if self.committed >= self.cap or any(
                    r.get("meter_fault") for r in self.records.values()
                ):
                    self.note_budget_stop()
        except BaseException:
            self.connection.close()
            raise

    def _validate(self, record):
        if (
            record["batch"] != self.batch
            or record["model"] not in STAGES
            or record["status"]
            not in {
                "reserved",
                "received",
                "unknown",
                "completed",
                "rejected",
                "invalid_label",
                "incomplete",
            }
            or record["chunk_id"] not in self.items
            or not self.items[record["chunk_id"]]["selected"]
            or record["origin"] not in ("new", "reused")
            or record["item_sha256"] != _sha(self.items[record["chunk_id"]])
        ):
            raise RuntimeError("V3 journal receipt belongs to a different plan or campaign")
        exposure = _uint(record["budget_nusd"])
        observed = _uint(record.get("cost_nusd", 0))
        reserved = _uint(record["reserved_nusd"])
        if not observed <= exposure or (
            record["status"] in ("reserved", "received", "unknown") and reserved != exposure
        ):
            raise RuntimeError("Invalid V3 journal accounting exposure")
        if record["origin"] == "new":
            expected = (
                record["input_token_bound"] * RATES[record["model"]][3]
                + record["max_output_tokens"] * RATES[record["model"]][4]
            )
            if (
                expected != reserved
                or not 0
                < record["preflight_input_tokens"]
                < record["input_token_bound"]
                < SHORT_CONTEXT
                or record["max_output_tokens"] != self.max_output[record["model"]]
            ):
                raise RuntimeError("Invalid V3 journal reservation")
        elif exposure or observed or reserved or record["status"] != "completed":
            raise RuntimeError("Invalid V3 historical reuse receipt")

    def _read_projection(self):
        touched = not self.dataset.exists()
        self.dataset.touch(exist_ok=True)
        if touched:
            fd = os.open(self.dataset.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        with self.dataset.open("r+b") as handle:
            while line := handle.readline():
                if not line.endswith(b"\n"):
                    if not any(r["status"] == "completed" for r in self.records.values()):
                        raise RuntimeError("Partial V3 data without a completed provenance receipt")
                    handle.truncate(handle.tell() - len(line))
                    handle.flush()
                    os.fsync(handle.fileno())
                    break
                row = json.loads(line)
                record = self.records.get(row.get("client_request_id"))
                if (
                    record is None
                    or record["status"] != "completed"
                    or _item_key(record) in self.projected
                    or row != self.row_builder(self.items[record["chunk_id"]], record)
                ):
                    raise RuntimeError("V3 dataset diverged from its completed journal receipts")
                self.projected.add(_item_key(record))

    def append(self, record):
        key = _item_key(record)
        if key not in self.projected:
            with self.dataset.open("ab") as handle:
                handle.write(
                    _json(self.row_builder(self.items[record["chunk_id"]], record)) + b"\n"
                )
                handle.flush()
                os.fsync(handle.fileno())
            self.projected.add(key)

    def put(self, record):
        client_id = record["client_request_id"]
        previous = self.records.get(client_id)
        with self.connection:
            self.connection.execute(
                "INSERT INTO receipts (id, data) VALUES (?, ?) "
                "ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                (client_id, _json(record).decode()),
            )
        self.committed += record["budget_nusd"]
        if previous is None:
            self.by_key[_item_key(record)].append(client_id)
        else:
            self.committed -= previous["budget_nusd"]
        self.records[client_id] = record

    def attempts(self, key):
        return [self.records[client] for client in self.by_key.get(key, ())]

    def pending(self, key):
        attempts = self.attempts(key)
        return len(attempts) < 4 and all(r.get("retryable") for r in attempts)

    def note_budget_stop(self):
        if self.budget_stopped:
            return
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO state VALUES ('budget_stop', 'true')")
        self.budget_stopped = True
        self.condition.notify_all()

    def check_dispatch(self, model):
        if self.fatal or self.provider_stop:
            raise ReviewGap(self.provider_stop or "driver_stopping")
        minimum = (INPUT_PAD + 1) * RATES[model][3] + self.max_output[model] * RATES[model][4]
        if self.budget_stopped or (self.committed + minimum > self.cap and not self.active):
            self.note_budget_stop()
            raise BudgetReached

    def reserve(self, record):
        with self.condition:
            wanted = record["reserved_nusd"]
            while (
                self.committed + wanted > self.cap
                and self.active
                and not self.fatal
                and not self.budget_stopped
                and self.provider_stop is None
            ):
                self.condition.wait()
            self.check_dispatch(record["model"])
            if self.committed + wanted > self.cap:
                self.note_budget_stop()
                raise BudgetReached
            if not self.pending(_item_key(record)):
                raise ReviewGap("prior_receipt")
            record = dict(record, total_reserved_nusd=self.committed + wanted)
            self.put(record)
            self.active.add(record["client_request_id"])
            return record

    def credential(self):
        with self.key_lock:
            if self.secret is None and not self.key_unavailable:
                try:
                    self.secret = (self.credential_loader or read_api_key)()
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    self.key_unavailable = True
            if self.key_unavailable:
                raise ReviewGap("preflight_credential_unavailable")
            return self.secret

    def finish(self, record):
        return _finish(record, self.items[record["chunk_id"]], label_decoder=self.label_decoder)

    def settle(self, received):
        with self.condition:
            try:
                self.put(received)
                finished = self.finish(received)
                self.put(finished)
                if finished.get("meter_fault"):
                    self.note_budget_stop()
                if finished["status"] == "completed":
                    self.append(finished)
                if finished.get("error_code") in CREDIT_EXHAUSTION:
                    self.provider_stop = finished["error_code"]
                elif finished.get("http_status") in (401, 402, 403):
                    self.provider_stop = f"provider_http_{finished['http_status']}"
                return finished
            finally:
                self.active.discard(received["client_request_id"])
                self.condition.notify_all()


def _review_job(ledger, item, model, reason, all_reasons, threshold, history, previous_work):
    job_key = item["chunk_id"], model
    if not ledger.pending(job_key):
        return
    try:
        legacy, proof = _frame_inputs(item, model, ledger.work)
    except (
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        raise ReviewGap(f"frames_{type(exc).__name__}") from exc
    reuse_only = reason == "historical_reuse_only" or (
        model == SOL and item.get("historical_sample") and item.get("designed_v3_sample") is False
    )
    base = {
        "batch": ledger.batch,
        "chunk_id": item["chunk_id"],
        "model": model,
        "item_sha256": _sha(item),
        "frame_proof": proof,
        "local_score_q25": threshold,
        "astra_reason": reason,
        "astra_eligibility": all_reasons,
        "historical_only": reuse_only,
    }
    historical, reuse_note = _reuse(history, previous_work, item, model, legacy, proof)
    if historical is not None:
        with ledger.condition:
            record = {**historical, **base}
            ledger.put(record)
            ledger.append(record)
        return
    if reuse_only:
        raise ReviewGap(reuse_note or "historical_receipt_missing")

    inputs = _request_inputs(legacy, item, model)
    version = (
        PROMPT_VERSION + "_" + item["review_focus"] if item.get("review_focus") else PROMPT_VERSION
    )
    _submit_review(ledger, item, model, inputs, base, version, reuse_note)


def _submit_review(ledger, item, model, inputs, base, prompt_version, reuse_note):
    job_key = item["chunk_id"], model
    limit = ledger.max_output[model]
    payload = _payload(inputs, model, max_output=limit)
    with ledger.condition:
        ledger.check_dispatch(model)
    with requests.Session() as session:
        session.trust_env = False
        session.headers["Authorization"] = "Bearer " + ledger.credential()
        with ledger.condition:
            ledger.check_dispatch(model)
        try:
            tokens, count_id = _count(session, inputs)
        except ReviewGap as exc:
            if str(exc) in {"preflight_http_401", "preflight_http_402", "preflight_http_403"}:
                with ledger.condition:
                    ledger.provider_stop = str(exc)
                    ledger.condition.notify_all()
            raise
        bound = tokens + INPUT_PAD
        if not prior._text(count_id) or not 0 < tokens < bound < SHORT_CONTEXT:
            raise ReviewGap("preflight_unverified_token_count")
        hold = bound * RATES[model][3] + limit * RATES[model][4]
        for attempt in range(len(ledger.attempts(job_key)), 4):
            client_id = str(uuid.uuid4())
            request_record = ledger.reserve(
                dict(
                    base,
                    origin="new",
                    status="reserved",
                    client_request_id=client_id,
                    endpoint=ENDPOINT,
                    credential_ref=ledger.credential_ref,
                    started_utc=now(),
                    reserved_nusd=hold,
                    budget_nusd=hold,
                    preflight_input_tokens=tokens,
                    input_token_bound=bound,
                    token_count_request_id=count_id,
                    max_output_tokens=limit,
                    request_sha256=_sha(payload),
                    historical_reuse_check=reuse_note,
                    prompt_version=prompt_version,
                )
            )
            cooldown = ""
            try:
                reply = session.post(
                    ENDPOINT,
                    json=payload,
                    headers={"X-Client-Request-Id": client_id},
                    allow_redirects=False,
                    timeout=(15, 480),
                )
            except requests.RequestException as exc:
                received = dict(request_record, error_code=type(exc).__name__)
            else:
                received = dict(
                    request_record,
                    http_status=reply.status_code,
                    request_id=reply.headers.get("x-request-id"),
                    api_project=reply.headers.get("openai-project"),
                    response_body_b64=base64.b64encode(reply.content).decode(),
                )
                cooldown = reply.headers.get("Retry-After", "")
            finished = ledger.settle(dict(received, status="received", finished_utc=now()))
            if not finished.get("retryable") or attempt == 3:
                return
            delay = (
                float(cooldown)
                if re.fullmatch(r"\d{1,9}(\.\d{1,6})?", cooldown)
                else 3 * 2**attempt
            )
            time.sleep(min(60, delay))


def _selection(ledger, items, thresholds):
    selected = []
    for chunk_id, item in items.items():
        sol = next(
            (r for r in ledger.attempts((chunk_id, SOL)) if r["status"] == "completed"), None
        )
        if sol is None:
            continue
        label = sol["label"]
        score = label["highlight_score"]
        reasons = []
        if item["kind"] == "control":
            if _blind_point(item, label, sol["frame_proof"])[0] is True:
                reasons.append("blind_missed_rally")
        elif label["is_rally"]:
            if (
                score >= 7
                and item["features_vector"]["local_score"] <= thresholds[item["video_id"]]
            ):
                reasons.append("low_local_score_high_sol")
            if 6 <= score <= 8:
                reasons.append("mid_score_rally")
        if reasons:
            selected.append((item, ASTRA, reasons[0], reasons, thresholds.get(item["video_id"])))
    return selected


def _stratify(jobs):
    groups = defaultdict(deque)
    for job in jobs:
        item = job[0]
        groups[
            (
                str(item.get("sample_stratum")),
                item["video_id"],
                str(item["cluster_id"]),
            )
        ].append(job)
    keys = deque(sorted(groups))
    while keys:
        group = keys.popleft()
        entries = groups[group]
        yield entries.popleft()
        if entries:
            keys.append(group)


def _run_stage(ledger, jobs, workers, history, previous_work):
    def execute(job):
        item, model, reason, reasons, threshold = job
        try:
            _review_job(ledger, item, model, reason, reasons, threshold, history, previous_work)
        except (BudgetReached, ReviewGap) as exc:
            return (item["chunk_id"], model), (
                "budget_stop" if isinstance(exc, BudgetReached) else str(exc)
            )
        except BaseException:
            with ledger.condition:
                ledger.fatal = True
                ledger.condition.notify_all()
            raise
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(
            outcome for outcome in pool.map(execute, _stratify(jobs)) if outcome is not None
        )


def _result(ledger, sol_jobs, astra_jobs, prospective_gaps, thresholds):
    gaps = []
    for item, model, reason, _, _ in (*sol_jobs, *astra_jobs):
        key = item["chunk_id"], model
        if key in ledger.projected:
            continue
        gap = dict(chunk_id=key[0], model_tier=key[1], astra_reason=reason)
        records = ledger.attempts(key)
        if records:
            final = records[-1]
            gap.update(
                status=final["status"],
                error_code=final.get("error_code"),
                client_request_id=final["client_request_id"],
            )
            if key in prospective_gaps:
                gap["resume_gap"] = prospective_gaps[key]
        else:
            gap["status"] = prospective_gaps.get(key, "missing_review_receipt")
        gaps.append(gap)
    for item, _, _, _, _ in sol_jobs:
        chunk_id = item["chunk_id"]
        if (chunk_id, SOL) not in ledger.projected:
            gaps.append(
                dict(chunk_id=chunk_id, model_tier=ASTRA, status="astra_eligibility_unresolved")
            )
    gaps.sort(key=lambda row: (row["model_tier"], row["chunk_id"]))
    usage = _totals(
        list(ledger.records.values()),
        ledger.budget_stopped,
    )
    historical = sum(job[2] == "historical_reuse_only" for job in astra_jobs)
    return {
        "batch": BATCH,
        "status": "completed_with_gaps" if gaps else "completed",
        "dataset": str(ledger.dataset),
        "selected_this_wave": len(sol_jobs),
        "completed_by_model": {
            model: sum(key[1] == model for key in ledger.projected) for model in STAGES
        },
        "astra_selected": len(astra_jobs) - historical,
        "astra_historical_reuse_only": historical,
        "astra_eligible_by_reason": dict(
            Counter(reason for job in astra_jobs for reason in job[3])
        ),
        "local_score_q25_by_video": thresholds,
        "gaps": gaps,
        "usage": usage,
    }


def _local_thresholds(items):
    thresholds = prior._thresholds(items.values())
    explicit = {}
    for item in items.values():
        if item["kind"] != "candidate" or "local_score_q25" not in item:
            continue
        video = item["video_id"]
        cutoff = item["local_score_q25"]
        if not prior._finite(cutoff) or (video in explicit and explicit[video] != cutoff):
            raise ValueError(f"Inconsistent frozen local-score threshold for {video}")
        explicit[video] = cutoff
    return {**thresholds, **explicit}


def run_reviews(plan: dict, work: Path, previous_work: Path, dataset: Path, workers=4) -> dict:
    """Resume a frozen V3 plan, using V1 receipts as read-only reuse evidence."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    work, previous_work, dataset = (Path(p).resolve() for p in (work, previous_work, dataset))
    if (
        work == previous_work
        or work.is_relative_to(previous_work)
        or dataset.is_relative_to(previous_work)
    ):
        raise RuntimeError("V3 cannot write inside its historical input")
    items = review_items(plan, work, dataset)
    for item in items.values():
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", item["chunk_id"])
            or not re.fullmatch(r"[a-f0-9]{64}", item["source_sha256"])
            or item.get("in_candidate") not in (None, False, True)
            or ("in_candidate" in item and type(item["in_candidate"]) not in (type(None), bool))
        ):
            raise ValueError("Invalid V3 evidence identity")
        probability = item.get("inclusion_probability")
        if probability is not None and (
            not prior._finite(probability)
            or not 0 <= probability <= 1
            or (item["selected"] and probability == 0)
        ):
            raise ValueError(f"Invalid inclusion probability for {item['chunk_id']}")
    thresholds = _local_thresholds(items)
    historical = _historical_index(previous_work, dataset)
    work.mkdir(parents=True, exist_ok=True)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    binding = {
        "batch": BATCH,
        "plan_sha256": _sha(plan),
        "dataset": str(dataset),
        "previous_work": str(previous_work),
        "cap_nusd": CAP,
        "rubric": RUBRIC,
        "prompt_version": PROMPT_VERSION,
        "endpoint": ENDPOINT,
        "rates_nusd": {model: list(RATES[model]) for model in STAGES},
        "frame_counts": FRAME_COUNTS,
        "max_output_tokens": MAX_OUTPUT,
        "input_token_bound_pad": INPUT_PAD,
        "short_context_limit": SHORT_CONTEXT,
        "blind_point_max_frame_distance_sec": BLIND_POINT_MAX_DISTANCE,
    }
    with (
        prior._exclusive_driver(
            work / ".review_driver.lock", "Another V3 review driver owns this work"
        ),
        prior._exclusive_driver(
            dataset.with_name(f".{dataset.name}.lock"),
            "Another review driver owns this dataset",
        ),
    ):
        ledger = _Ledger(work, dataset, items, binding)
        with closing(ledger.connection):
            sol_jobs = [
                (item, SOL, None, [], thresholds.get(item["video_id"]))
                for item in items.values()
                if item["selected"]
            ]
            gaps = _run_stage(ledger, sol_jobs, workers, historical, previous_work)
            astra = _selection(ledger, items, thresholds)
            eligible_by_id = {job[0]["chunk_id"] for job in astra}
            imported = [
                (item, ASTRA, "historical_reuse_only", [], thresholds.get(item["video_id"]))
                for chunk_id, item in items.items()
                if item["selected"]
                and (chunk_id, ASTRA) in historical
                and chunk_id not in eligible_by_id
            ]
            save(
                work / "astra_selection.json",
                [
                    dict(chunk_id=item["chunk_id"], astra_reason=reason, reasons=reasons)
                    for item, _, reason, reasons, _ in (*astra, *imported)
                ],
            )
            gaps.update(_run_stage(ledger, imported, workers, historical, previous_work))
            for reason in ("blind_missed_rally", "low_local_score_high_sol", "mid_score_rally"):
                jobs = [job for job in astra if job[2] == reason]
                gaps.update(_run_stage(ledger, jobs, workers, historical, previous_work))
            result = _result(ledger, sol_jobs, [*astra, *imported], gaps, thresholds)
            save(work / "review_status.json", result)
            return result
