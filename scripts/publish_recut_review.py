#!/usr/bin/env python3
"""Install the verified A01-A08 review for one active Studio workspace owner."""

import argparse
import json
import math
import os
import sqlite3
import tempfile
from pathlib import Path

from publish_experiment_review import digest, publish_media, read_json

SAMPLE_IDS = [f"A{index:02d}" for index in range(1, 9)]
FRAME_RATE = 30


def publish(input_dir: Path, data_dir: Path, owner_id: str) -> dict:
    input_dir = input_dir.resolve(strict=True)
    data_dir = data_dir.resolve(strict=True)
    recut_dir = input_dir / "recut_20261203"
    manifest = read_json(recut_dir / "manifest.json")
    reel = manifest["reel"]
    items = manifest["items"]
    if reel["order"] != SAMPLE_IDS or [item["id"] for item in items] != SAMPLE_IDS:
        raise ValueError("Expected the A01-A08 review in manifest order")

    database_uri = (data_dir / "state.sqlite3").as_uri() + "?mode=ro"
    with sqlite3.connect(database_uri, uri=True) as db:
        owner = db.execute(
            "SELECT id FROM users WHERE id = ? AND active = 1", (owner_id,)
        ).fetchone()
    if owner is None:
        raise ValueError("An active workspace owner is required")

    directory = data_dir / "experiment-review"
    media_dir = directory / "media"
    directory.mkdir(mode=0o700, exist_ok=True)
    media_dir.mkdir(mode=0o700, exist_ok=True)

    def install(path: Path, expected: str) -> str:
        source = path.resolve(strict=True)
        if not source.is_relative_to(input_dir) or digest(source) != expected:
            raise ValueError(f"Media does not match the supplied manifest: {path.name}")
        return publish_media(input_dir, media_dir, str(source.relative_to(input_dir)), expected)

    samples = []
    total_frames = 0
    for item in items:
        filename = item["id"] + ".mp4"
        start, end = item["start"], item["end"]
        original_start, original_end = item["original_start"], item["original_end"]
        if (
            item["first_reel_frame"] != total_frames
            or not isinstance(item["frames"], int)
            or item["frames"] <= 0
            or not math.isclose(item["video_seconds"], item["frames"] / FRAME_RATE, abs_tol=1e-6)
            or not 0 <= start <= original_start < original_end <= end
        ):
            raise ValueError(f"Invalid review timing: {item['id']}")
        samples.append({
            "id": item["id"],
            "reel_start_sec": total_frames / FRAME_RATE,
            "original": {
                "media": install(input_dir / filename, item["old_asset_sha256"]),
                "start": original_start,
                "end": original_end,
            },
            "recut": {
                "media": install(recut_dir / filename, item["sha256"]),
                "start": start,
                "end": end,
            },
        })
        total_frames += item["frames"]

    if (
        total_frames != reel["frames"]
        or not math.isclose(reel["video_seconds"], total_frames / FRAME_RATE, abs_tol=1e-6)
    ):
        raise ValueError("Reel timing does not match the eight clips")
    reel_id = install(recut_dir / reel["filename"], reel["sha256"])
    catalog = {
        "owner_id": owner_id,
        "reel": {"media": reel_id, "duration_sec": reel["video_seconds"]},
        "samples": samples,
    }
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "recut.json"
        staged.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
        staged.chmod(0o600)
        os.replace(staged, directory / "recut.json")
    return {"reel_sha256": reel_id, "samples": len(samples), "duration_sec": reel["video_seconds"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--owner-id", required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.input_dir, args.data_dir, args.owner_id)))
