"""Structured, first-party visual adjudication. Only observable evidence is requested."""

import base64
import json
import math
import os
from pathlib import Path

from .common import ASTRA, FPS, SOL
from .edits import EDGE_STATUS
from .media import images

ENDPOINT = "https://api.openai.com/v1/responses"
KEY_REF = "file:TT_DISTILL_OPENAI_KEY_FILE"
NANO = 1_000_000_000
CAP = 120 * NANO
# Nanodollars per token, Standard short context: regular, read, 30m write, 12h write, output.
RATES = {SOL: (2000, 100, 2500, 5000, 10000), ASTRA: (8000, 400, 10000, 20000, 40000)}
TYPES = ["發球搶攻", "中遠台相持", "防守救球", "失誤", None]
DISPUTES = ["edge_ball", "net_touch", "extreme_save"]
IDLE = ["ball_retrieval", "toweling", "pre_serve_bouncing", "dead_wait"]
ACTIVITY = [*IDLE, "active_play", "other", "unclear"]
PROMPTS = Path(__file__).with_name("prompts")
PROMPT = (PROMPTS / "candidate.txt").read_text().removesuffix("\n")
POINT_PROMPT = (PROMPTS / "activity.txt").read_text().removesuffix("\n")


def read_api_key():
    if SOL in {"teacher-sol", "teacher-astra"} or ASTRA in {"teacher-sol", "teacher-astra"}:
        raise RuntimeError("Configure both teacher model IDs before sending requests")
    path = os.environ.get("TT_DISTILL_OPENAI_KEY_FILE")
    if not path:
        raise RuntimeError("Set TT_DISTILL_OPENAI_KEY_FILE to the study key file")
    key = Path(path).read_text().strip()
    if not key:
        raise RuntimeError("The study key file is empty")
    return key


def object_schema(fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def build(c, stage, *, image_loader=images):
    ev, paths = image_loader(c, stage)
    start, end = round(c["start_frame"] / FPS, 4), round(c["end_frame"] / FPS, 4)
    text = {
        "window_source_seconds": [start, end],
        "source_seconds_for_frames_1_to_n": ev["frame_source_sec"],
    }
    confidence = {"type": "number", "minimum": 0, "maximum": 1}
    if stage.startswith("cut_"):
        side = stage.split("_")[1]
        text.update(
            candidate_source_seconds=[
                round(c["candidate_start_frame"] / FPS, 4),
                round(c["candidate_end_frame"] / FPS, 4),
            ],
            possible_impact_source_seconds=ev["transient_sec"],
            temporal_bins=ev["temporal_bins"],
        )
        frame = {
            "anyOf": [{"type": "integer", "minimum": 1, "maximum": len(paths)}, {"type": "null"}]
        }
        fields = {
            "status": {"type": "string", "enum": EDGE_STATUS},
            "confidence": confidence,
            "before_frame": frame,
            "after_frame": frame,
            "same_play_frame": frame,
            "observation": {"type": "string"},
        }
        prompt = (
            "找出指定候選窗中那一個主桌回合的完整起訖。12 張圖依原片時間排序。"
            "若畫面中有兩個回合，絕對不可接到另一球。音峰也可能來自鄰桌。"
        )
        prompt += (
            "本次只找開始，從候選回合往前追到發球或第一拍。before_frame 為最後一張尚未開球，"
            "after_frame 為緊接可見開球或同一回合動作的影格。"
            "same_play_frame 為最早可辨同一回合的影格。"
            if side == "start"
            else "本次只找結束，從候選回合往後追到死球。before_frame 為最後一張同一球仍在進行，"
            "after_frame 為緊接可辨死球的影格。same_play_frame 為最晚可辨同一回合的影格。"
        )
        prompt += (
            "若確實看見切換即用 observed 並填入前後兩張影格，號碼由 1 起算且嚴格遞增。"
            "若同一球明確延續到本次尋找方向的畫面邊緣用 continues。"
            "看不清、被遮住或疑為別球用 uncertain。"
            "未觀察到切換的 before_frame、after_frame 填 null。"
            "無法辨認同一球的 same_play_frame 填 null。"
            "請用一句繁體中文指出可回看驗證的主桌動作。"
        )
    elif stage == "idle":
        text.update(
            target_frame=ev["frame_indices"].index(c["point_frame"]) + 1,
            target_source_seconds=round(c["point_frame"] / FPS, 4),
        )
        fields = {
            "activity": {"type": "string", "enum": ACTIVITY},
            "confidence": confidence,
            "observation": {"type": "string"},
        }
        prompt = POINT_PROMPT
    else:
        text.update(
            possible_impact_source_seconds=ev["transient_sec"],
            eight_equal_bins__peak_count_near_motion_far_motion=ev["temporal_bins"],
        )
        boundary = {
            "anyOf": [{"type": "number", "minimum": start, "maximum": end}, {"type": "null"}]
        }
        event = object_schema(
            {
                "frame": {"type": "integer", "minimum": 1, "maximum": len(paths)},
                "observation": {"type": "string"},
            }
        )
        fields = {
            "is_rally": {"type": "boolean"},
            "highlight_score": {"type": "number", "minimum": 1, "maximum": 10},
            "confidence": confidence,
            "rally_type": {"type": ["string", "null"], "enum": TYPES},
            "precise_start_sec": boundary,
            "precise_end_sec": boundary,
            "disputed_events": {"type": "array", "items": {"type": "string", "enum": DISPUTES}},
            "tags": {"type": "array", "items": {"type": "string"}},
            "evidence_events": {"type": "array", "items": event},
            "evidence_summary": {"type": "string"},
            "scoring_key": {"type": ["string", "null"]},
        }
        prompt = PROMPT
        if stage == "astra":
            prompt += (
                "\n這是獨立的 12 幀複核。具體指出一至四個可見攻防轉換或救球事件與其影格。"
                "得分是否可確定請明示。"
            )
    content = [
        {"type": "input_text", "text": json.dumps(text, ensure_ascii=False, separators=(",", ":"))}
    ]
    for p in paths:
        content.append(
            {
                "type": "input_image",
                "detail": "high",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode(),
            }
        )
    model = ASTRA if stage == "astra" or stage.startswith("cut_") else SOL
    api_input = {
        "model": model,
        "instructions": prompt,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": "xhigh" if model == ASTRA else "high"},
        "text": {
            "format": {
                "type": "json_schema",
                "name": "table_tennis_review",
                "strict": True,
                "schema": object_schema(fields),
            }
        },
    }
    return api_input, ev


def cost(model, usage):
    ordinary, read, write30, write12, out = RATES[model]
    n, m = usage["input_tokens"], usage["output_tokens"]
    d = usage.get("input_tokens_details") or {}
    cached = d.get("cached_tokens", 0)
    written = d.get("cache_write_tokens", 0)
    extended = (d.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens", 0)
    if not (
        0 < n < 272000 and m >= 0 and 0 <= extended <= written <= n and 0 <= cached <= n - written
    ):
        raise ValueError("Unsupported short-context token receipt")
    actual = (
        (n - cached - written) * ordinary
        + cached * read
        + (written - extended) * write30
        + extended * write12
        + m * out
    )
    upper = actual if "cache_write_tokens" in d else actual + (n - cached) * (write12 - ordinary)
    return actual, upper


def needs_astra(label):
    return 6.0 <= label["highlight_score"] <= 8.5 or bool(label["disputed_events"])


def check_label(label, c, stage, frames):
    if not 0 <= label["confidence"] <= 1:
        raise ValueError("Invalid confidence")
    if stage.startswith("cut_"):
        if label["status"] not in EDGE_STATUS or not label["observation"].strip():
            raise ValueError("Invalid point-boundary result")

        def source_time(index):
            if index is None:
                return None
            if type(index) is not int or not 1 <= index <= len(frames):
                raise ValueError("Unknown source frame in boundary result")
            return round(frames[index - 1] / FPS, 4)

        a, b = source_time(label["before_frame"]), source_time(label["after_frame"])
        if label["status"] == "observed" and (a is None or b is None or a >= b):
            label = dict(
                label, status="uncertain", boundary_note="missing or unordered transition evidence"
            )
        return dict(
            label,
            frame_before_sec=a,
            frame_after_sec=b,
            same_play_sec=source_time(label["same_play_frame"]),
        )
    if stage == "idle":
        if label["activity"] not in ACTIVITY or not label["observation"].strip():
            raise ValueError("Invalid time sample")
        return label
    if (
        type(label["is_rally"]) is not bool
        or not 1 <= label["highlight_score"] <= 10
        or label["rally_type"] not in TYPES
        or set(label["disputed_events"]) - set(DISPUTES)
        or not label["evidence_summary"].strip()
    ):
        raise ValueError("Invalid game label")
    lo, hi = c["start_frame"] / FPS, c["end_frame"] / FPS
    a, b = label["precise_start_sec"], label["precise_end_sec"]
    if any(
        not math.isfinite(v) or not lo - 0.001 <= v <= hi + 0.001 for v in (a, b) if v is not None
    ):
        raise ValueError("Precise boundary outside source window")
    if a is not None and b is not None and a >= b:
        label = dict(
            label,
            precise_start_sec=None,
            precise_end_sec=None,
            boundary_note="model returned unordered boundaries",
        )
    events = []
    for event in label["evidence_events"]:
        idx = event["frame"] - 1
        if not 0 <= idx < len(frames) or not event["observation"].strip():
            raise ValueError("Invalid frame citation")
        events.append(dict(event, source_sec=round(frames[idx] / FPS, 4)))
    return dict(label, evidence_events=sorted(events, key=lambda e: e["frame"]))
