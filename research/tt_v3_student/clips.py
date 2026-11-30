"""Render time-aligned private MP4 examples and a score-blind review pack."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from research.tt_highlights_v1.common import digest, read, save, write_text
from research.tt_v3_student.corpus import load, original


def overlap(a: dict, b: dict) -> float:
    if a["video_id"] != b["video_id"]:
        return 0.0
    a, b = a["timestamps"], b["timestamps"]
    shared = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    return shared / (max(a["end"], b["end"]) - min(a["start"], b["start"]))


def choose_distinct(rows: list[dict], limit: int, exclude: tuple[dict, ...] = ()) -> list[dict]:
    found = []
    for row in rows:
        if not any(overlap(row, other) >= 0.33 for other in (*exclude, *found)):
            found.append(row)
        if len(found) == limit:
            break
    return found


def _probe(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return json.loads(result.stdout)


def _verify_out(path: Path) -> dict:
    info = _probe(path)
    streams = {s["codec_type"]: s for s in info.get("streams", [])}
    duration = float(info["format"]["duration"])
    if (
        streams.get("video", {}).get("codec_name") != "h264"
        or streams.get("audio", {}).get("codec_name") != "aac"
        or duration <= 0
    ):
        raise ValueError("The clip must have playable H.264 video and AAC audio")
    return {"seconds": duration, "sha256": digest(path), "bytes": path.stat().st_size}


def render(source: dict, row: dict, path: Path, *, label: str | None = None) -> dict:
    original_path = original(source)
    if label is not None and not re.fullmatch(r"A\d{2}", label):
        raise ValueError("Invalid anonymous review label")
    times = row["timestamps"]
    start, end = max(0.0, times["start"]), min(source["duration"], times["end"])
    if end <= start:
        raise ValueError("Clip interval is outside the source")
    context = path.with_suffix(".json")
    identity = {
        "source_sha256": source["sha256"],
        "chunk_id": row["chunk_id"],
        "timestamps": {"start": start, "end": end},
        "overlay": label,
    }
    if context.exists():
        receipt = read(context)
        if any(receipt[k] != v for k, v in identity.items()) or digest(path) != receipt["sha256"]:
            raise ValueError("Rendered clip no longer matches its receipt")
        return receipt
    vf = (
        "scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        "pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30"
    )
    if label:
        vf += (
            f",drawtext=text={label}:x=20:y=20:fontsize=36:fontcolor=white"
            ":box=1:boxcolor=black@0.8:boxborderw=10"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as sandbox:
        target = Path(sandbox) / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "2",
                "-ss",
                f"{start:.6f}",
                "-i",
                str(original_path),
                "-t",
                f"{end - start:.6f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-filter_threads",
                "1",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "22",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "96k",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
            capture_output=True,
        )
        evidence = _verify_out(target)
        if abs(evidence["seconds"] - (end - start)) > 0.15:
            raise ValueError("Cut duration differs from its requested time interval")
        os.replace(target, path)
    evidence.update(identity, file=str(path))
    save(context, evidence)
    return evidence


def _queue(held: list[dict]) -> list[dict]:
    categories = defaultdict(list)
    for row in held:
        score = row["highlight_score"]
        group = (
            "compelling"
            if row["is_rally"] and score >= 7
            else ("ordinary" if row["is_rally"] else "non_rally")
        )
        categories[group].append(row)
    # Give both held-out films coverage within each rating band using only frozen labels.
    selected: list[dict] = []
    for name, limit in (("compelling", 6), ("ordinary", 6), ("non_rally", 6)):
        pool = defaultdict(list)
        for row in sorted(categories[name], key=lambda r: r["chunk_id"]):
            pool[row["video_id"]].append(row)
        width = max(map(len, pool.values()))
        alternating = [rows[i] for i in range(width) for rows in pool.values() if len(rows) > i]
        selected.extend(choose_distinct(alternating, limit, tuple(selected)))
    # Interleave the groups and avoid exposing teacher scores or model names.
    mapping = sorted(selected, key=lambda r: digest_key(r["chunk_id"]))
    if len(mapping) != 18:
        raise ValueError("A blind review requires 18 distinct windows")
    return mapping


def digest_key(value: str) -> bytes:
    return hashlib.sha256(("v3-human-review-order/" + value).encode()).digest()


RATING_FIELDS = ("clip_id", "score_0_to_10", "review_group", "note")


def write_rating_template(path: Path, clips: list[dict]) -> None:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(RATING_FIELDS)
    writer.writerows((clip["id"], "", "", "") for clip in clips)
    write_text(path, output.getvalue())


def blind_pack(root: Path, work: Path, corpus: dict) -> dict:
    folder = root / "reports/model_benchmark_clips/human_review"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    chosen = _queue(corpus["split"]["val"])

    def one(entry: tuple[int, dict]) -> dict:
        order, row = entry
        label = f"A{order:02d}"
        receipt = render(
            corpus["sources"][row["video_id"]], row, folder / f"{label}.mp4", label=label
        )
        return dict(receipt, id=label, source=row["video_id"])

    with ThreadPoolExecutor(max_workers=3) as pool:
        clips = list(pool.map(one, enumerate(chosen, 1)))
    target = folder / "blind_review.mp4"
    with tempfile.TemporaryDirectory(dir=folder) as sandbox:
        sandbox = Path(sandbox)
        result = sandbox / "review.mp4"
        inputs = [arg for row in clips for arg in ("-threads", "1", "-i", row["file"])]
        pads = "".join(f"[{i}:v:0][{i}:a:0]" for i in range(len(clips)))
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                *inputs,
                "-filter_complex_threads",
                "2",
                "-filter_complex",
                f"{pads}concat=n={len(clips)}:v=1:a=1[v][a]",
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-r",
                "30",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "22",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-b:a",
                "96k",
                "-movflags",
                "+faststart",
                str(result),
            ],
            check=True,
            capture_output=True,
        )
        evidence = _verify_out(result)
        os.replace(result, target)
    # All raw source identities and times stay in the private receipt.
    elapsed = 0.0
    for row in clips:
        row["reel_start_sec"] = round(elapsed, 4)
        elapsed += row["seconds"]
    if abs(evidence["seconds"] - elapsed) > 0.6:
        raise ValueError("Blind clip concat duration differs from its cut list")
    evidence.update(path=str(target), clips=clips)
    save(work / "human_blind_manifest.json", evidence)
    write_rating_template(folder / "ratings_template.csv", clips)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root, work = args.root.resolve(), args.work.resolve()
    result = blind_pack(root, work, load(root))
    print({k: v for k, v in result.items() if k != "clips"}, flush=True)


if __name__ == "__main__":
    main()
