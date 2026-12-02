"""Review previously unseen original-camera windows using timestamped frame sheets."""

import argparse
import base64
import hashlib
import io
import os
from collections import Counter, defaultdict
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from PIL import Image, ImageDraw

from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v5 import corpus
from research.tt_scene_v5_1 import golden, reviews
from research.tt_v3_student.corpus import jsonl

VERSION = "v5_1_timestamped_original_frame_sheet_1"
LIMITS = {reviews.SOL: 1200, reviews.ASTRA: 1600}


def _review_interval(row):
    return row | {"timestamps": row.get("review_window", row["timestamps"])}


def _source_window(source, start, end, role, batch):
    identity = {"source": source["sha256"], "start": start, "end": end}
    item = dict(
        chunk_id=source["sha256"] + "_ind_" + reviews.meter._sha(identity)[:16],
        video_id=source["video_id"],
        session_id=source["session_id"],
        video_path=source["video_path"],
        source_size=source["size"],
        source_mtime_ns=source["mtime_ns"],
        source_sha256=source["sha256"],
        timestamps={"start": start, "end": end},
        cluster_id="original_timeline",
        source_aspect=source["metadata"]["width"] / source["metadata"]["height"],
        candidate_slice=role,
    )
    count = 15 if role == "elite_match" else 12
    training = batch == reviews.DRILL_SUPPORT
    specification = {reviews.ASTRA: (count, 512, 0.0)}
    if training:
        specification[reviews.SOL] = (count, 512, 0.0)
    return reviews.item_view(
        item,
        source["duration"],
        {"first_impact_sec": None, "burst": 0, "local_score": 0.0},
        specification,
        reason="original_timeline_independent_review",
        split="train_support" if training else "golden_eval",
    )


def freeze(root, batch, roster):
    work = root / reviews.WORK
    parent = root / corpus.WORK
    training = batch == reviews.DRILL_SUPPORT
    fields = {
        "manifest": parent / "source_manifest.json",
        "reference": parent / "merged_reference.jsonl",
        "augmentation": work / "augmentation_plan.json",
        "initial_golden": root / golden.RAW,
        "roster": roster,
    }
    if not training:
        fields["drill_review_plan"] = work / f"{reviews.DRILL_SUPPORT}_plan.json"
    proof = {name: digest(path) for name, path in fields.items()}
    filename = work / f"{batch}_plan.json"
    cap = reviews.stage_cap(root, batch)
    if filename.is_file():
        frozen = read(filename)
        if frozen["input_sha256"] != proof or frozen["cap_nusd"] != cap:
            raise ValueError("Supplementary review input or budget changed after freezing")
        return frozen

    sources = corpus.source_manifest(root)["sources"]
    existing = defaultdict(list)
    for item in jsonl(fields["reference"]) + jsonl(fields["initial_golden"]):
        evidence = _review_interval(item) if training else item
        existing[item["video_id"]].append(evidence)
    prior = read(fields["augmentation"])["items"]
    if not training:
        prior += read(fields["drill_review_plan"])["items"]
    for row in prior:
        existing[row["video_id"]].extend(
            row | {"timestamps": view["timestamps"]} for view in row["views"].values()
        )
    selected = []
    for entry in read(roster):
        matched = [
            s for key, s in sources.items() if key.removeprefix("v_").startswith(entry["source"])
        ]
        if len(matched) != 1:
            raise ValueError("The time roster must reference an unambiguous original source")
        source = matched[0]
        start, end, role = entry["start"], entry["end"], entry["role"]
        if not (0 <= start < end <= source["duration"] and 4 <= end - start <= 12):
            raise ValueError("Supplementary window must have 4 to 12 source seconds")
        if training and (source["session_id"] != reviews.SESSION or role != "warm_up_drill"):
            raise ValueError("Training support must be a new 11/28 borderline drill window")
        if role not in {"warm_up_drill", "elite_match"}:
            raise ValueError("Supplementary enrollment is restricted to the underfilled categories")
        item = _source_window(source, start, end, role, batch)
        if any(reviews.overlaps(item, old) for old in existing[source["video_id"]]):
            raise ValueError(f"Overlapping source review interval {entry}")
        existing[source["video_id"]].append(item)
        selected.append(item)
    if not selected or (training and len(selected) > 5):
        raise ValueError("The supplementary roster does not meet the review scope")
    result = dict(
        batch=batch,
        cap_nusd=cap,
        rubric=VERSION,
        max_output_tokens=LIMITS,
        input_sha256=proof,
        items=selected,
    )
    save(filename, result)
    return result


def request(item, model, work):
    envelope, proof = reviews.request(item, model, work)
    content = envelope["input"][0]["content"]
    widths, height, padding = 384, 228, 20
    count = len(content) - 1
    columns = 3
    sheet = Image.new(
        "RGB", (widths * columns, (height + padding) * ((count + columns - 1) // columns))
    )
    draw = ImageDraw.Draw(sheet)
    for index, (source, time) in enumerate(
        zip(content[1:], proof["frame_source_sec"], strict=True)
    ):
        raw = base64.b64decode(source["image_url"].split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as frame:
            aspect = item["source_aspect"]
            if aspect > 1 and frame.width == frame.height:
                inset = max(0, (frame.height - round(frame.width / aspect)) // 2)
                frame = frame.crop((0, inset, frame.width, frame.height - inset))
            frame.thumbnail((widths, height), Image.Resampling.LANCZOS)
            x, y = (index % columns) * widths, (index // columns) * (height + padding)
            sheet.paste(frame, (x + (widths - frame.width) // 2, y), None)
            draw.text((x + 7, y + height + 3), f"{index + 1}   {time:.3f} s", fill="white")
    encoded = io.BytesIO()
    sheet.save(encoded, format="JPEG", quality=89)
    image = encoded.getvalue()
    envelope["input"][0]["content"] = [
        content[0],
        {
            "type": "input_image",
            "detail": "high",
            "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii"),
        },
    ]
    envelope["reasoning"] = {"effort": "low"}
    envelope["instructions"] += (
        "\n連續影格排列在一張圖中，依標示的影格編號閱讀。"
        "逐格看同一張主桌的兩名選手。定點重複回送或同一練習循環與一分裡的變速、"
        "較大的補位或收尾分開判斷。可數的擊球只含影格中能確認的動作。"
        "各個描述欄位不超過一句，事件依影格編號排序。"
    )
    target = work / proof["manifest"]
    image_path = target.with_name("frame_sheet.jpg")
    image_path.write_bytes(image)
    proof = proof | {
        "sheet_sha256": hashlib.sha256(image).hexdigest(),
        "sheet": str(image_path.relative_to(work)),
        "sheet_columns": columns,
    }
    return envelope, proof


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--roster", required=True, type=Path)
    cli.add_argument("--stage", required=True, choices=("drill", "gold"))
    cli.add_argument("--send", action="store_true")
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--priority", type=Path)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    os.umask(0o077)
    training = args.stage == "drill"
    batch = reviews.DRILL_SUPPORT if training else reviews.GOLDEN_SUPPLEMENT
    root = args.root.resolve()
    lock_file = root / reviews.WORK / ("augmentation.lock" if training else "golden.lock")
    with lock_file.open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        plan = freeze(root, batch, args.roster)
        take = [item["chunk_id"] for item in plan["items"]]
        if args.priority:
            ranked = read(args.priority)
            if len(set(ranked)) != len(ranked) or not set(ranked) <= set(take):
                raise ValueError("Supplementary priority contains invalid or duplicate windows")
            take = ranked
        if args.pilot:
            first_by_role = {}
            for row in plan["items"]:
                first_by_role.setdefault(row["candidate_slice"], row["chunk_id"])
            take = list(first_by_role.values())

        def draw(jobs, ledger):
            ordered = [
                job
                for key in take
                for job in jobs
                if job[0]["chunk_id"] == key and ledger.pending((key, job[1]))
            ]
            yield ordered[: args.limit]

        print(
            {
                "cap_usd": plan["cap_nusd"] / reviews.meter.NANO,
                "windows": dict(Counter(item["candidate_slice"] for item in plan["items"])),
            },
            flush=True,
        )
        if args.send:
            reviews.run(
                root,
                plan,
                reviews.DRILL_DATA if training else reviews.GOLDEN_SUPPLEMENT_DATA,
                4,
                draw=draw,
                request_builder=request,
            )


if __name__ == "__main__":
    main()
