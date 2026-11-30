"""Use multi-window original-PTS sheets for a budgeted independent scene review."""

import argparse
import base64
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from PIL import Image, ImageDraw

from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v5 import corpus
from research.tt_scene_v5_1 import golden, reviews
from research.tt_v3_student.corpus import jsonl

BATCH = reviews.GOLDEN_CONTEXT
SCREEN = reviews.WORK / "context-screen"
PLAN = reviews.WORK / f"{BATCH}_plan.json"
LABEL_NAMES = {"D": "warm_up_drill", "M": "match_play", "I": "idle", "U": "uncertain"}
VERSION = "original_pts_multiwindow_scene_evidence_1"
PROMPT = (
    "在每一橫列，從左到右是該列同一主桌的原片影格。列首標的是片號與影格數。"
    "只在同一錄製場景的列之間用動作前後文。每列單獨分類與引用其影格。"
    "D 是固定路線反覆回送或餵球練習，須見重複站位和回擊循環。沒拍到發球不代表練球。"
    "M 是有發接序列、變線應對或一分終結的比賽。I 是等候或撿球。U 是證據不足。"
    "前後跳接不是同一分。只數可見擊球，球影、落點與得分者看不清則寫不明。"
    "精彩分為 1 至 10，M 以外填 null。戰術轉換值用 true/false/null。"
    '只回傳 JSON 物件 {"rows":[[片號,類別,信心整數0至100,精彩分,可見拍數或null,'
    "戰術轉換值,[至少兩個遞增影格編號],站位短句,球路短句,分類與收尾短句]]}。"
    "每列必答。三個短句用繁體中文各至多十六字。有根據才指認結果。"
)


def freeze(root, groups_path):
    parent, work = root / corpus.WORK, root / reviews.WORK
    paths = {
        "screen": root / SCREEN / "candidates.json",
        "sources": parent / "source_manifest.json",
        "reference": parent / "merged_reference.jsonl",
        "augmentation": work / "augmentation_plan.json",
        "additional_training": work / f"{reviews.DRILL_SUPPORT}_plan.json",
        "benchmark": root / golden.DATA,
        "groups": groups_path,
    }
    bound = {key: digest(path) for key, path in paths.items() if key != "benchmark"}
    cap = reviews.stage_cap(root, BATCH)
    file = root / PLAN
    if file.exists():
        existing = read(file)
        if existing["inputs"] != bound or existing["cap_nusd"] != cap:
            raise ValueError("The frozen context review inputs or budget changed")
        return existing
    roster = {entry["ordinal"]: entry for entry in read(paths["screen"])}
    excluded = defaultdict(list)
    for row in jsonl(paths["benchmark"]) + jsonl(paths["reference"]):
        excluded[row["video_id"]].append(row)
    for name in ("augmentation", "additional_training"):
        for row in read(paths[name])["items"]:
            excluded[row["video_id"]].extend(
                row | {"timestamps": view["timestamps"]} for view in row["views"].values()
            )
    sources = read(paths["sources"])["sources"]
    groups = []
    for ordinals in read(groups_path):
        if not 1 <= len(ordinals) <= 12:
            raise ValueError("A review sheet must list one to twelve windows")
        windows = [roster[index] for index in ordinals]
        for row in windows:
            source = sources[row["video_id"]]
            if any(row[key] != source[key] for key in ("session_id", "video_path")) or (
                row["source_sha256"] != source["sha256"]
                or any(reviews.overlaps(row, prior) for prior in excluded[row["video_id"]])
            ):
                raise ValueError("Context window must be source-bound and independent")
            excluded[row["video_id"]].append(row)
        groups.append(
            {
                "chunk_id": "context_" + reviews.meter._sha(windows)[:24],
                "selected": True,
                "source_sha256": windows[0]["source_sha256"],
                "selection_reason": "resolve_scene_with_same_camera_context",
                "views": {reviews.ASTRA: {}},
                "windows": windows,
            }
        )
    if not groups:
        raise ValueError("The context review has no candidate sheets")
    result = {
        "batch": BATCH,
        "rubric": VERSION,
        "cap_nusd": cap,
        "max_output_tokens": {reviews.ASTRA: 1850},
        "initial_benchmark_sha256": digest(paths["benchmark"]),
        "inputs": bound,
        "items": groups,
    }
    save(file, result)
    return result


def request(item, model, work):
    width, height = 176, 103
    frames = max(len(row["frame_paths"]) for row in item["windows"])
    sheet = Image.new("RGB", (width * frames, (height + 16) * len(item["windows"])), "#18202a")
    draw = ImageDraw.Draw(sheet)
    cues = {}
    for i, row in enumerate(item["windows"]):
        media = work.parent / SCREEN.name
        original = read(media / row["frame_manifest"])
        paths = [media / value for value in row["frame_paths"]]
        current = Path(row["video_path"]).stat()
        if (
            (current.st_size, current.st_mtime_ns) != (row["source_size"], row["source_mtime_ns"])
            or original["source_sha256"] != row["source_sha256"]
            or original["frame_pts"] != row["frame_pts"]
            or original["frame_source_sec"] != row["frame_source_sec"]
            or original["interval_seconds"] != row["timestamps"]
            or not original["is_complete"]
            or original["sha256"] != [digest(path) for path in paths]
        ):
            raise ValueError("A source-PTS review frame no longer matches its proof")
        y = i * (height + 16)
        draw.text((4, y + 2), f"#{row['ordinal']}   {len(paths)} frames", fill="white")
        for j, path in enumerate(paths):
            with Image.open(path) as image:
                active_height = round(image.width / row["source_aspect"])
                top = (image.height - active_height) // 2
                x0, y0, x1, y1 = row["crop"]
                frame = image.crop(
                    (
                        x0 * image.width,
                        top + y0 * active_height,
                        x1 * image.width,
                        top + y1 * active_height,
                    )
                )
                frame.thumbnail((width, height), Image.Resampling.LANCZOS)
                sheet.paste(frame, (j * width + (width - frame.width) // 2, y + 16))
        cues[str(row["ordinal"])] = {
            "video_group": row["video_id"][2:10],
            "source_sec": [round(time, 3) for time in original["frame_source_sec"]],
        }
    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=90)
    encoded = buffer.getvalue()
    name = item["chunk_id"] + ".jpg"
    (work / name).write_bytes(encoded)
    return (
        {
            "model": model,
            "instructions": PROMPT,
            "reasoning": {"effort": "low"},
            "text": {"format": {"type": "json_object"}},
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "依影格表回傳 JSON。\n"
                            + json.dumps(cues, separators=(",", ":")),
                        },
                        {
                            "type": "input_image",
                            "detail": "high",
                            "image_url": "data:image/jpeg;base64,"
                            + base64.b64encode(encoded).decode(),
                        },
                    ],
                }
            ],
        },
        {"sheet": name, "sheet_sha256": hashlib.sha256(encoded).hexdigest(), "cues": cues},
    )


def decode(record, item, body):
    text = next(
        (
            content["text"]
            for message in body.get("output", [])
            if message.get("type") == "message"
            for content in message["content"]
            if content["type"] == "output_text"
        ),
        None,
    )
    values = json.loads(text)["rows"]
    results, gaps = [], []
    by_id = {row["ordinal"]: row for row in item["windows"]}
    seen = set()
    for value in values:
        if not isinstance(value, list) or len(value) != 10 or type(value[0]) is not int:
            continue
        ordinal, code, confidence, score, strokes, tactical, citations, place, ball, outcome = value
        if ordinal in seen or ordinal not in by_id:
            raise ValueError("Duplicate or unknown window in the atlas response")
        seen.add(ordinal)
        row = by_id[ordinal]
        times = row["frame_source_sec"]
        if (
            code not in LABEL_NAMES
            or type(confidence) is not int
            or not 0 <= confidence <= 100
            or (code == "M" and (type(score) not in (int, float) or not 1 <= score <= 10))
            or (code != "M" and score is not None)
            or (
                strokes is not None and (type(strokes) is not int or not 0 <= strokes <= len(times))
            )
            or (tactical is not None and type(tactical) is not bool)
            or not isinstance(citations, list)
            or len(citations) < 2
            or any(type(frame) is not int or not 1 <= frame <= len(times) for frame in citations)
            or citations != sorted(set(citations))
            or not all(isinstance(note, str) and note.strip() for note in (place, ball, outcome))
        ):
            gaps.append(ordinal)
            continue
        events = [
            {
                "frame": frame,
                "source_seconds": times[frame - 1],
                "source_pts": row["frame_pts"][frame - 1],
            }
            for frame in citations
        ]
        results.append(
            {
                key: row[key]
                for key in (
                    "video_id",
                    "source_sha256",
                    "chunk_id",
                    "session_id",
                    "timestamps",
                    "candidate_slice",
                )
            }
            | {
                "review_window": row["timestamps"],
                "model_tier": reviews.ASTRA,
                "review_batch": BATCH,
                "split": "golden_eval",
                "response_id": record["response_id"],
                "client_request_id": record["client_request_id"],
                "confidence": confidence / 100,
                "scene_type": LABEL_NAMES[code],
                "contextual_only": False,
                "highlight_score": score,
                "visible_strokes": strokes,
                "tactical_rally": tactical,
                "brief_reason": outcome,
                "positioning_summary": place,
                "ball_path_summary": ball,
                "outcome_summary": outcome,
                "evidence_events": events,
                "observed_start_sec": events[0]["source_seconds"],
                "observed_end_sec": events[-1]["source_seconds"],
                "frame_manifest": "../" + SCREEN.name + "/" + row["frame_manifest"],
                "sheet": record["frame_proof"]["sheet"],
                "sheet_sha256": record["frame_proof"]["sheet_sha256"],
            }
        )
    return {"windows": results, "missing": sorted(by_id.keys() - seen), "invalid": sorted(gaps)}


def row_builder(item, record):
    return {
        "chunk_id": item["chunk_id"],
        "client_request_id": record["client_request_id"],
        "model_tier": record["model"],
        "response_id": record["response_id"],
        "cost_usd": record["cost_nusd"] / reviews.meter.NANO,
        **record["label"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--groups", type=Path, required=True)
    cli.add_argument("--send", action="store_true")
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    if not args.send:
        # Local-only preparation leaves the existing review campaign available.
        pending = read(args.groups)
        print(
            {
                "groups": list(map(len, pending)),
                "cap_usd": reviews.stage_cap(root, BATCH) / reviews.meter.NANO,
            }
        )
        return
    with (root / reviews.WORK / "golden.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        locked = freeze(root, args.groups)
        print(Counter(len(x["windows"]) for x in locked["items"]), flush=True)

        def draw(jobs, ledger):
            pending = [job for job in jobs if ledger.pending((job[0]["chunk_id"], job[1]))]
            for job in pending[: args.limit]:
                yield [job]

        reviews.run(
            root,
            locked,
            reviews.GOLDEN_CONTEXT_DATA,
            1,
            draw=draw,
            request_builder=request,
            label_decoder=decode,
            row_builder=row_builder,
        )


if __name__ == "__main__":
    main()
