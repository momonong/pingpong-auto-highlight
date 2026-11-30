"""Blind visual reviews with one durable append per chunk and provider model."""

import base64
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import pairwise, zip_longest
from pathlib import Path
from threading import Condition, Event, Lock

import requests

from research.tt_highlights_v1.common import ASTRA, SOL, now, read, save
from research.tt_highlights_v1.judge import (
    ACTIVITY,
    DISPUTES,
    ENDPOINT,
    KEY_REF,
    NANO,
    RATES,
    TYPES,
    cost,
    object_schema,
    read_api_key,
)

CAP = 50 * NANO
ASTRA_LIMIT = 50
ASTRA_TARGET_MIN = 30
JOURNAL = "labeling_receipts"
BATCH = "tt_cluster_distill_v1"
REJECTED = {400, 401, 402, 403, 404, 413, 422, 429}
RETRYABLE_COUNT = {429, 500, 502, 503, 504}
STAGES = {SOL: "sol", ASTRA: "astra"}
FRAME_COUNTS = {SOL: 8, ASTRA: 12}
MAX_OUTPUT = {SOL: 4096, ASTRA: 8192}
PROMPT = (
    "判讀原片主桌的真實桌球片段。圖片依時間排序。"
    "is_rally 代表可辨的主桌回合或發球後立即進攻。等待、撿球及發球準備不算。"
    "1 至 3 分為空檔，4 至 5 分為極短或無法判明，6 分為一般回合，7 分有明顯攻防變化，"
    "8 至 10 分須指出具體高難度、多拍對抗或逆轉的亮點。"
    "只用繁體中文提供精簡可回看的觀察摘要。用 1 至 4 個實際輸入影格指出選手站位、"
    "可見擊球、出球方向或攻防轉換。frame 以 1 起算。visible_strokes 只數可見的拍，"
    "無法確認時填 null。得分方、落點、擦網、擦邊或拍數無法確認時在 uncertainties 交代。"
    "precise_start_sec 和 precise_end_sec 只填可辨的發球及死球原片秒數，不清楚各自填 null。"
    "無足夠視覺依據時，scoring_key 與 rally_type 可填 null，disputed_events 留空。"
    "tags 用簡短英文。"
)
POINT_PROMPT = (
    "這是定點抽樣。target_frame 為指定影格，用鄰近影格幫助判定該時點主桌的活動："
    "ball_retrieval 撿球、toweling 擦汗、pre_serve_bouncing 發球前準備、dead_wait 死球等待、"
    "active_play 實際發球或在打球、other 其他、unclear 不清楚。"
    "target_is_rally 在 active_play 填 true，其他可辨活動填 false，unclear 填 null。"
    "摘要具體指出定點當下的站位或動作。"
)


class BudgetReached(Exception):
    """No further reservation fits at this price."""


class ReviewGap(Exception):
    """A request could not be labeled and had no response to publish."""


def prepare_frames(item, count, work):
    from .frames import prepare_frames as extract

    return extract(item, count, work)


def _encoded_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _plan_items(plan):
    items = {}
    for source in plan["items"]:
        item = dict(source)
        chunk_id = item["chunk_id"]
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in items:
            raise ValueError("Plan requires non-empty, globally unique chunk_id values")
        item["video_path"] = str(item["video_path"])
        start, end = (item["timestamps"][key] for key in ("start", "end"))
        if not _finite(start) or not _finite(end) or not 0 <= start < end:
            raise ValueError(f"Invalid timestamps for {chunk_id}")
        if item["kind"] == "control":
            point = source["point_sec"]
            if not _finite(point) or not start <= point < end:
                raise ValueError(f"Invalid control target for {chunk_id}")
            item["point_sec"] = point
        elif item["kind"] != "candidate" or not _finite(item["features_vector"]["local_score"]):
            raise ValueError(f"Invalid candidate features for {chunk_id}")
        if type(item["selected"]) is not bool:
            raise ValueError(f"Invalid selection flag for {chunk_id}")
        # Normalize JSON containers before persisting and comparing on resume.
        items[chunk_id] = json.loads(_encoded_json(item))
    return items


def _thresholds(items):
    scores = defaultdict(list)
    for item in items:
        if item["kind"] == "candidate":
            scores[item["video_id"]].append(item["features_vector"]["local_score"])
    return {
        video: sorted(values)[math.ceil(len(values) / 4) - 1] for video, values in scores.items()
    }


def _build(item, model, work):
    count = item.get("review_frame_count", FRAME_COUNTS[model])
    evidence, paths = prepare_frames(item, count, work)
    start, end = (item["timestamps"][key] for key in ("start", "end"))
    times = list(evidence["frame_source_sec"])
    indices = list(evidence["frame_indices"])
    hashes = list(evidence["sha256"])
    if (
        not len(paths) == len(times) == len(indices) == len(hashes) == count
        or any(not _finite(value) or not start - 0.1 <= value <= end + 0.1 for value in times)
        or any(type(value) is not int or value < 0 for value in indices)
        or any(a > b for a, b in pairwise(times))
        or any(a > b for a, b in pairwise(indices))
    ):
        raise ValueError("Invalid source frame evidence")
    boundary = {"anyOf": [{"type": "number", "minimum": start, "maximum": end}, {"type": "null"}]}
    fields = {
        "is_rally": {"type": "boolean"},
        "highlight_score": {"type": "number", "minimum": 1, "maximum": 10},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "rally_type": {"type": ["string", "null"], "enum": TYPES},
        "precise_start_sec": boundary,
        "precise_end_sec": boundary,
        "disputed_events": {"type": "array", "items": {"type": "string", "enum": DISPUTES}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "evidence_events": {
            "type": "array",
            "items": object_schema(
                {
                    "frame": {"type": "integer", "minimum": 1, "maximum": count},
                    "observation": {"type": "string"},
                }
            ),
        },
        "evidence_summary": {"type": "string"},
        "scoring_key": {"type": ["string", "null"]},
        "visible_strokes": {"type": ["integer", "null"], "minimum": 0},
        "uncertainties": {"type": "string"},
    }
    timeline = {
        "window_source_seconds": [start, end],
        "source_seconds_for_frames_1_to_n": times,
    }
    instructions = PROMPT
    if item["kind"] == "control":
        point = item["point_sec"]
        exact_index = evidence.get("point_frame_index")
        point_frame = (
            indices.index(exact_index)
            if exact_index is not None
            else min(range(count), key=lambda i: abs(times[i] - point))
        )
        timeline.update(
            target_source_seconds=point,
            target_frame=point_frame + 1,
            target_frame_source_seconds=times[point_frame],
        )
        fields.update(
            target_is_rally={"type": ["boolean", "null"]},
            center_activity={"type": "string", "enum": ACTIVITY},
        )
        instructions += "\n" + POINT_PROMPT
    content = [{"type": "input_text", "text": _encoded_json(timeline).decode()}]
    for path, checksum in zip(paths, hashes, strict=True):
        image = Path(path).read_bytes()
        if not image.startswith(b"\xff\xd8") or hashlib.sha256(image).hexdigest() != checksum:
            raise ValueError("JPEG evidence no longer matches its manifest")
        content.append(
            {
                "type": "input_image",
                "detail": "high",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
            }
        )
    return {
        "model": model,
        "instructions": instructions,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": "xhigh" if model == ASTRA else "high"},
        "text": {
            "format": {
                "type": "json_schema",
                "name": "table_tennis_cluster_review",
                "strict": True,
                "schema": object_schema(fields),
            }
        },
    }, {"frame_indices": indices, "frame_source_sec": times, "sha256": hashes}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _decode(record, body):
    text = "".join(
        content["text"]
        for output in body["output"]
        if output["type"] == "message"
        for content in output.get("content", [])
        if content["type"] == "output_text"
    )
    label = json.loads(text)
    item = record["item"]
    score, confidence = label["highlight_score"], label["confidence"]
    if (
        type(label["is_rally"]) is not bool
        or not _finite(score)
        or not 1 <= score <= 10
        or not _finite(confidence)
        or not 0 <= confidence <= 1
        or label["rally_type"] not in TYPES
        or not _text(label["evidence_summary"])
        or not isinstance(label["uncertainties"], str)
        or (label["scoring_key"] is not None and not _text(label["scoring_key"]))
        or not isinstance(label["disputed_events"], list)
        or set(label["disputed_events"]) - set(DISPUTES)
        or not isinstance(label["tags"], list)
        or not all(_text(tag) for tag in label["tags"])
    ):
        raise ValueError("Invalid label")
    strokes = label["visible_strokes"]
    if strokes is not None and (type(strokes) is not int or strokes < 0):
        raise ValueError("Invalid visible stroke count")
    lo, hi = (item["timestamps"][key] for key in ("start", "end"))
    start, end = (label[key] for key in ("precise_start_sec", "precise_end_sec"))
    if any(
        not _finite(value) or not lo <= value <= hi for value in (start, end) if value is not None
    ):
        raise ValueError("Invalid source time")
    if start is not None and end is not None and start >= end:
        label.update(
            precise_start_sec=None,
            precise_end_sec=None,
            boundary_note="model returned unordered boundaries",
        )
    times = record["frame_source_sec"]
    frames = record["frame_indices"]
    events = []
    if (
        not isinstance(label["evidence_events"], list)
        or not 1 <= len(label["evidence_events"]) <= 4
    ):
        raise ValueError("Invalid evidence events")
    for event in label["evidence_events"]:
        frame = event["frame"]
        if (
            type(frame) is not int
            or not 1 <= frame <= len(times)
            or not _text(event["observation"])
        ):
            raise ValueError("Invalid evidence citation")
        events.append(
            {
                "frame": frame,
                "source_sec": times[frame - 1],
                "source_frame": frames[frame - 1],
                "observation": event["observation"],
            }
        )
    label["evidence_events"] = sorted(events, key=lambda e: e["frame"])
    if item["kind"] == "control":
        activity = label["center_activity"]
        target = label["target_is_rally"]
        expected = None if activity == "unclear" else activity == "active_play"
        if activity not in ACTIVITY or target is not expected:
            raise ValueError("Invalid center activity")
    return label


def _row(record):
    item, label = record["item"], record["label"]
    events = label["evidence_events"]
    observations = [label["evidence_summary"]]
    observations.extend(
        f"{e['source_sec']:g}s（第 {e['frame']} 幀）{e['observation']}" for e in events
    )
    observations.append(
        "可見拍數不確定"
        if label["visible_strokes"] is None
        else f"可見 {label['visible_strokes']} 拍"
    )
    observations.extend(label[key] for key in ("scoring_key", "uncertainties") if label[key])
    row = {
        key: item[key]
        for key in (
            "chunk_id",
            "video_id",
            "video_path",
            "cluster_id",
            "kind",
            "timestamps",
            "features_vector",
        )
    }
    keys = (
        "is_rally",
        "highlight_score",
        "confidence",
        "rally_type",
        "precise_start_sec",
        "precise_end_sec",
        "disputed_events",
        "tags",
        "evidence_events",
        "scoring_key",
        "visible_strokes",
        "uncertainties",
        "boundary_note",
    )
    row.update({key: label[key] for key in keys if key in label})
    if item["kind"] == "control":
        row.update(
            point_sec=item["point_sec"],
            target_is_rally=label["target_is_rally"],
            center_activity=label["center_activity"],
        )
    return dict(
        row,
        evidence_summary=label["evidence_summary"],
        model_tier=record["model"],
        stage=STAGES[record["model"]],
        frame_indices=record["frame_indices"],
        frame_source_sec=record["frame_source_sec"],
        frame_sha256=record["frame_sha256"],
        explanation_kind="observable_evidence_summary",
        reasoning_cot="。".join(part.strip().rstrip("。") for part in observations) + "。",
        local_score_q25=record["local_score_q25"],
        astra_reason=record["astra_reason"],
        request_id=record["request_id"],
        response_id=record["response_id"],
        client_request_id=record["client_request_id"],
        usage=record["usage"],
        cost_usd=record["cost_nusd"] / NANO,
    )


def _records(work):
    barrier = work / ".labeling_receipts.lock"
    if barrier.exists():
        with barrier.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            records = [read(path) for path in sorted((work / JOURNAL).glob("*.json"))]
    else:
        records = []
    if any(record["batch"] != BATCH or record["model"] not in RATES for record in records):
        raise RuntimeError("Found receipts that belong to another experiment")
    return records


def _summary(records, budget_stop):
    by_model = {}
    for model in STAGES:
        metered = [r for r in records if r["model"] == model and "cost_nusd" in r]
        by_model[model] = {
            "calls": len(metered),
            "input_tokens": sum(r["usage"]["input_tokens"] for r in metered),
            "output_tokens": sum(r["usage"]["output_tokens"] for r in metered),
            "cost_usd": sum(r["cost_nusd"] for r in metered) / NANO,
        }
    spent = sum(r.get("cost_nusd", 0) for r in records)
    committed = sum(r["budget_nusd"] for r in records)
    return {
        "cap_usd": CAP / NANO,
        "spent_usd": spent / NANO,
        "held_usd": (committed - spent) / NANO,
        "remaining_usd": (CAP - committed) / NANO,
        "spend_upper_usd": committed / NANO,
        "peak_reserved_usd": max((r["total_reserved_nusd"] for r in records), default=0) / NANO,
        "by_model": by_model,
        "budget_stop": budget_stop or committed >= CAP,
        "receipt_statuses": dict(Counter(r["status"] for r in records)),
    }


def usage_summary(work: Path) -> dict:
    """Read spend and unresolved holds for this campaign without loading credentials."""
    work = Path(work)
    return _summary(_records(work), (work / "labeling_budget_stop.json").is_file())


class Ledger:
    def __init__(self, work, dataset):
        self.work = work
        self.dataset = dataset
        self.journal = work / JOURNAL
        self.journal.mkdir(exist_ok=True)
        self.barrier = work / ".labeling_receipts.lock"
        self.barrier.touch(exist_ok=True)
        self.condition = Condition()
        self.active = set()
        self.fatal = Event()
        self.records = {r["client_request_id"]: r for r in _records(work)}
        self.by_key = defaultdict(list)
        self.committed = 0
        self.stop_path = work / "labeling_budget_stop.json"
        self.hard_stop = self.stop_path.exists()
        self.projected = {}
        for r in self.records.values():
            self.by_key[self.key(r)].append(r["client_request_id"])
            self.committed += r["budget_nusd"]
            self.hard_stop |= r.get("over_reservation", False)
        for ids in self.by_key.values():
            if sum(self.records[c]["status"] != "rejected" for c in ids) > 1:
                raise RuntimeError("Duplicate non-rejected paid receipt")
        self._read_projection()
        for r in list(self.records.values()):
            if r["status"] == "received":
                self.finish(r)
            elif r["status"] == "completed":
                self._append(r)

    @staticmethod
    def key(record):
        return (record["item"]["chunk_id"], record["model"])

    def _read_projection(self):
        # Refuse to truncate anything unless this batch owns the existing complete lines.
        self.dataset.parent.mkdir(parents=True, exist_ok=True)
        if not self.dataset.exists():
            with self.dataset.open("xb"):
                pass
            fd = os.open(self.dataset.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        with self.dataset.open("r+b") as inp:
            while line := inp.readline():
                if not line.endswith(b"\n"):
                    if not self.records:
                        raise RuntimeError(
                            "Found a partial dataset line without this batch's receipts"
                        )
                    inp.truncate(inp.tell() - len(line))
                    inp.flush()
                    os.fsync(inp.fileno())
                    break
                row = json.loads(line)
                record = self.records.get(row.get("client_request_id"))
                key = (row["chunk_id"], row["model_tier"])
                if (
                    key in self.projected
                    or record is None
                    or record["status"] != "completed"
                    or key != self.key(record)
                    or row != _row(record)
                ):
                    raise RuntimeError(
                        "Dataset rows do not match this batch's unique completed receipts"
                    )
                self.projected[key] = record["client_request_id"]

    def _append(self, record):
        key = self.key(record)
        if key in self.projected:
            if self.projected[key] != record["client_request_id"]:
                raise RuntimeError("Conflicting projection for the same chunk and model")
            return
        with self.dataset.open("ab") as out:
            out.write(_encoded_json(_row(record)) + b"\n")
            out.flush()
            os.fsync(out.fileno())
        self.projected[key] = record["client_request_id"]

    def _put(self, record):
        client_id = record["client_request_id"]
        prior = self.records.get(client_id)
        with self.barrier.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            save(self.journal / f"{client_id}.json", record)
        self.committed += record["budget_nusd"]
        if prior is None:
            self.by_key[self.key(record)].append(client_id)
        else:
            self.committed -= prior["budget_nusd"]
        self.records[client_id] = record.copy()

    def pending(self, chunk_id, model):
        ids = self.by_key.get((chunk_id, model), [])
        return not ids or (
            len(ids) < 4 and all(self.records[c].get("retryable", False) for c in ids)
        )

    def mark_budget_stop(self, reason):
        self.hard_stop = True
        if not self.stop_path.exists():
            save(
                self.stop_path,
                {
                    "utc": now(),
                    "cap_nusd": CAP,
                    "committed_nusd": self.committed,
                    "reason": reason,
                },
            )

    def reserve(self, record):
        with self.condition:
            if not self.pending(*self.key(record)):
                raise ReviewGap("prior_receipt")
            potential = record["reserved_nusd"]
            while (
                not self.fatal.is_set()
                and not self.hard_stop
                and self.committed + potential > CAP
                and self.active
            ):
                self.condition.wait()
            if self.fatal.is_set():
                raise ReviewGap("driver_stopping")
            if self.hard_stop or self.committed + potential > CAP:
                self.mark_budget_stop("next_reservation_exceeds_cap")
                raise BudgetReached
            record["total_reserved_nusd"] = self.committed + potential
            self._put(record)
            self.active.add(record["client_request_id"])

    def release_worker(self, client_id):
        with self.condition:
            self.active.remove(client_id)
            self.condition.notify_all()

    def received(self, record):
        with self.condition:
            self._put(record)
            return self.finish(record)

    def finish(self, record):
        record = record.copy()
        status, error = record.get("http_status"), None
        if status is None:
            # A transport failure provides no authoritative billing result.
            record.update(status="unknown")
        else:
            try:
                body = json.loads(base64.b64decode(record["response_body_b64"]))
            except (ValueError, TypeError):
                body = None
            if status != 200:
                error = _error_code(body)
                rejected = (
                    status in REJECTED
                    and isinstance(body, dict)
                    and isinstance(body.get("error"), dict)
                    and bool(body["error"])
                )
                record.update(
                    error_code=error,
                    status="rejected" if rejected else "unknown",
                    retryable=rejected and status == 429 and error == "rate_limit_exceeded",
                    budget_nusd=0 if rejected else record["reserved_nusd"],
                )
            else:
                record = self._finish_ok(record, body)
        self._put(record)
        if record.get("over_reservation"):
            self.hard_stop = True
            self.mark_budget_stop("metered_cost_exceeded_reservation")
        if record["status"] == "completed":
            self._append(record)
        return record

    @staticmethod
    def _finish_ok(record, body):
        if not isinstance(body, dict):
            return dict(record, status="unknown", error_code="unreadable_response")
        r = dict(
            record,
            response_id=body.get("id"),
            response_status=body.get("status"),
            returned_model=body.get("model"),
            service_tier=body.get("service_tier"),
            usage=body.get("usage"),
        )
        if (
            not r["request_id"]
            or not _text(r["response_id"])
            or r["returned_model"] != r["model"]
            or r["service_tier"] not in ("default", "standard")
        ):
            return dict(r, status="unknown", error_code="response_identity_mismatch")
        try:
            usage = r["usage"]
            if any(type(usage[k]) is not int for k in ("input_tokens", "output_tokens")):
                raise ValueError("Non-integer token count")
            exact, upper = cost(r["model"], usage)
            if type(exact) is not int or not 0 <= exact <= upper < 2**63:
                raise ValueError("Invalid metered cost")
        except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
            return dict(r, status="unknown", error_code="unusable_usage")
        r.update(cost_nusd=exact, budget_nusd=upper, over_reservation=upper > r["reserved_nusd"])
        if body.get("status") != "completed":
            return dict(r, status="incomplete", error_code="response_not_completed")
        try:
            label = _decode(r, body)
        except (AttributeError, KeyError, TypeError, ValueError):
            return dict(r, status="invalid_label", error_code="unusable_label")
        return dict(r, status="completed", label=label)

    def _abort(self):
        self.fatal.set()
        with self.condition:
            self.condition.notify_all()


def _error_code(body):
    detail = body.get("error") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        code = detail.get("code") or detail.get("type")
        if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", code):
            return code
    return "unspecified"


def _count(session, inputs):
    for attempt in range(3):
        try:
            reply = session.post(
                ENDPOINT + "/input_tokens",
                json=inputs,
                allow_redirects=False,
                timeout=(15, 120),
            )
        except requests.RequestException as exc:
            raise ReviewGap(f"preflight_{type(exc).__name__}") from exc
        if reply.status_code not in RETRYABLE_COUNT or attempt == 2:
            break
        time.sleep(2**attempt)
    if reply.status_code != 200:
        raise ReviewGap(f"preflight_http_{reply.status_code}")
    try:
        n = reply.json()["input_tokens"]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReviewGap("preflight_invalid_token_count") from exc
    if type(n) is not int or not 0 < n < 200000:
        raise ReviewGap("preflight_invalid_token_count")
    return n, reply.headers.get("x-request-id")


def _review(ledger, item, model, threshold, reason, secret):
    with ledger.condition:
        if ledger.hard_stop or (ledger.committed >= CAP and not ledger.active):
            ledger.mark_budget_stop("cap_reached")
            raise BudgetReached
    try:
        inputs, evidence = _build(item, model, ledger.work)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise ReviewGap(f"frames_{type(exc).__name__}") from exc
    with requests.Session() as session:
        session.trust_env = False
        session.headers["Authorization"] = "Bearer " + secret
        tokens, count_id = _count(session, inputs)
        max_out = MAX_OUTPUT[model]
        hold = (tokens + 1024) * RATES[model][3] + max_out * RATES[model][4]
        payload = dict(inputs, store=False, service_tier="default", max_output_tokens=max_out)
        payload_hash = hashlib.sha256(_encoded_json(payload)).hexdigest()
        for attempt in range(4):
            client_id = str(uuid.uuid4())
            record = {
                "batch": BATCH,
                "client_request_id": client_id,
                "model": model,
                "item": item,
                "status": "reserved",
                "started_utc": now(),
                "endpoint": ENDPOINT,
                "credential_ref": KEY_REF,
                "reserved_nusd": hold,
                "budget_nusd": hold,
                "preflight_input_tokens": tokens,
                "token_count_request_id": count_id,
                "max_output_tokens": max_out,
                "request_sha256": payload_hash,
                "frame_indices": evidence["frame_indices"],
                "frame_source_sec": evidence["frame_source_sec"],
                "frame_sha256": evidence["sha256"],
                "local_score_q25": threshold,
                "astra_reason": reason,
            }
            ledger.reserve(record)
            try:
                try:
                    reply = session.post(
                        ENDPOINT,
                        json=payload,
                        headers={"X-Client-Request-Id": client_id},
                        allow_redirects=False,
                        timeout=(15, 480),
                    )
                except requests.RequestException as exc:
                    record.update(error_code=type(exc).__name__)
                    retry_delay = ""
                else:
                    record.update(
                        http_status=reply.status_code,
                        request_id=reply.headers.get("x-request-id"),
                        api_project=reply.headers.get("openai-project"),
                        response_body_b64=base64.b64encode(reply.content).decode(),
                    )
                    retry_delay = reply.headers.get("Retry-After", "")
                record.update(status="received", finished_utc=now())
                result = ledger.received(record)
            finally:
                ledger.release_worker(client_id)
            if not result.get("retryable") or attempt == 3:
                return
            with ledger.condition:
                if not ledger.pending(*ledger.key(record)):
                    return
            delay = (
                float(retry_delay)
                if re.fullmatch(r"\d{1,9}(\.\d{1,6})?", retry_delay)
                else 3 * 2**attempt
            )
            time.sleep(min(60, delay))


def _run_stage(ledger, jobs, key, workers):
    if not jobs:
        return []
    queue = iter(jobs)
    queue_lock = Lock()

    def worker():
        gaps = []
        try:
            while not ledger.fatal.is_set():
                with queue_lock:
                    job = next(queue, None)
                if job is None:
                    break
                item, model, threshold, reason = job
                try:
                    _review(ledger, item, model, threshold, reason, key)
                except (BudgetReached, ReviewGap) as exc:
                    gaps.append(
                        {
                            "chunk_id": item["chunk_id"],
                            "model_tier": model,
                            "status": "budget_stop" if isinstance(exc, BudgetReached) else str(exc),
                        }
                    )
        except BaseException:
            ledger._abort()
            raise
        return gaps

    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(worker) for _ in range(min(workers, len(jobs)))]
        try:
            return [gap for future in futures for gap in future.result()]
        except BaseException:
            ledger._abort()
            raise


def _astra_selection(ledger, defer):
    path = ledger.work / "astra_selection.json"
    frozen = read(path) if path.exists() else []
    chosen = {entry["chunk_id"] for entry in frozen}
    if len(chosen) != len(frozen) or len(frozen) > ASTRA_LIMIT:
        raise RuntimeError("Invalid Astra selection ledger")
    if defer or len(frozen) == ASTRA_LIMIT:
        return frozen
    # Keep quotas across waves and distribute each priority tier over videos and clusters.
    eligible = defaultdict(lambda: defaultdict(list))
    for r in ledger.records.values():
        item = r["item"]
        if r["model"] != SOL or r["status"] != "completed" or item["kind"] != "candidate":
            continue
        chunk = item["chunk_id"]
        if chunk in chosen:
            continue
        label = r["label"]
        score, local, threshold = (
            label["highlight_score"],
            item["features_vector"]["local_score"],
            r["local_score_q25"],
        )
        if label["is_rally"] and score >= 7 and local <= threshold:
            priority, reason, rank = 0, "low_local_score_high_sol", (local, -score)
        elif label["disputed_events"]:
            priority, reason, rank = 1, "disputed_rally", (label["confidence"], -score)
        elif label["is_rally"] and 6 <= score <= 8:
            priority, reason, rank = 2, "mid_score_rally", (label["confidence"], -score)
        else:
            continue
        group = (item["video_id"], str(item["cluster_id"]))
        eligible[priority][group].append(
            (
                rank,
                chunk,
                {
                    "chunk_id": chunk,
                    "local_score_q25": threshold,
                    "astra_reason": reason,
                    "local_score": local,
                    "sol_highlight_score": score,
                },
            )
        )
    for priority in sorted(eligible):
        groups = [sorted(values) for _, values in sorted(eligible[priority].items())]
        for entries in zip_longest(*groups):
            frozen.extend(entry[2] for entry in entries if entry is not None)
            if len(frozen) >= ASTRA_LIMIT:
                break
        if len(frozen) >= ASTRA_LIMIT:
            break
    frozen = frozen[:ASTRA_LIMIT]
    if frozen or not path.exists():
        save(path, frozen)
    return frozen


@contextmanager
def _exclusive_driver(path, message):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(message) from exc
        yield


def run_reviews(plan: dict, work: Path, dataset: Path, workers=6) -> dict:
    """Run or resume one wave using a campaign-wide receipt and budget ledger."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    items = _plan_items(plan)
    thresholds = _thresholds(items.values())
    work, dataset = Path(work).resolve(), Path(dataset).resolve()
    work.mkdir(parents=True, exist_ok=True)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with (
        _exclusive_driver(work / ".labeling.lock", "Another review driver owns this campaign"),
        _exclusive_driver(
            dataset.with_name(f".{dataset.name}.lock"),
            "Another review driver owns this dataset",
        ),
    ):
        manifest = work / "labeling_batch.json"
        binding = {"batch": BATCH, "dataset": str(dataset), "cap_nusd": CAP}
        if manifest.exists() and read(manifest) != binding:
            raise RuntimeError("Campaign dataset or budget differs from its original binding")
        ledger = Ledger(work, dataset)
        if not manifest.exists():
            save(manifest, binding)
        for r in ledger.records.values():
            chunk_id = r["item"]["chunk_id"]
            if chunk_id in items and r["item"] != items[chunk_id]:
                raise ValueError(f"Frozen source data changed for {chunk_id}")
        deferred = plan.get("defer_astra", False)
        sol_jobs = [
            (item, SOL, thresholds.get(item["video_id"]), None)
            for chunk_id, item in items.items()
            if item["selected"] and ledger.pending(chunk_id, SOL)
        ]
        key = None
        if sol_jobs and not ledger.hard_stop and ledger.committed < CAP:
            key = read_api_key()
        gaps = _run_stage(ledger, sol_jobs, key, workers)
        selection = _astra_selection(ledger, deferred)
        astra_jobs = []
        if not deferred:
            sol = {
                r["item"]["chunk_id"]: r["item"]
                for r in ledger.records.values()
                if r["model"] == SOL and r["status"] == "completed"
            }
            astra_jobs = [
                (sol[e["chunk_id"]], ASTRA, e["local_score_q25"], e["astra_reason"])
                for e in selection
                if ledger.pending(e["chunk_id"], ASTRA)
            ]
            if astra_jobs and key is None and not ledger.hard_stop and ledger.committed < CAP:
                key = read_api_key()
            for priority in (True, False):
                batch = [
                    job for job in astra_jobs if (job[3] == "low_local_score_high_sol") == priority
                ]
                gaps.extend(_run_stage(ledger, batch, key, workers))
        completed = Counter(model for _, model in ledger.projected)
        blocked = {}
        for r in ledger.records.values():
            chunk_id, model = ledger.key(r)
            if r["status"] != "completed" and ledger.key(r) not in ledger.projected:
                # Rejected retries are superseded by the corresponding unresolved attempt.
                prior = blocked.get((chunk_id, model))
                if prior is None or prior["status"] == "rejected" or r["status"] != "rejected":
                    blocked[chunk_id, model] = {
                        "chunk_id": chunk_id,
                        "model_tier": model,
                        "status": "unknown" if r["status"] == "reserved" else r["status"],
                        "client_request_id": r["client_request_id"],
                        "error_code": r.get("error_code"),
                    }
        gaps.extend(blocked.values())
        result = {
            "dataset": str(dataset),
            "selected_this_wave": sum(item["selected"] for item in items.values()),
            "completed_by_model": {model: completed[model] for model in STAGES},
            "astra_deferred": deferred,
            "astra_selected": len(selection),
            "astra_target_min": ASTRA_TARGET_MIN,
            "astra_shortfall": None if deferred else max(0, ASTRA_TARGET_MIN - completed[ASTRA]),
            "local_score_q25_by_video": thresholds,
            "gaps": sorted(gaps, key=lambda g: (g["chunk_id"], g["model_tier"], g["status"])),
            "usage": _summary(list(ledger.records.values()), ledger.stop_path.exists()),
        }
        save(work / "review_status.json", result)
        return result
