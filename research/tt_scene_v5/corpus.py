"""Freeze original recordings and true capture groups before any V5 labeling."""

import json
import sqlite3
import subprocess
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from research.tt_highlights_v1.common import digest, read, save
from research.tt_v3_student import corpus as prior

WORK = Path("data/experiments/tt-scene-v5-cross-session-20261130")
DATASET = Path("dataset/tt_scene_distill_v5_cross_session.jsonl")
WEIGHTS = Path("data/models/v5_scene_ranker.npz")
ARCHIVE_DAYS = {"2026-01-26", "2026-04-25"}
ORIGINAL_DAYS = {"20261121", "20261128", "20261129"}
INVENTORY = Path("docs/evidence/rally-validity-v6/input-receipts.json")


def metadata(path: Path) -> dict:
    run = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:format_tags=creation_time:stream=width,height,codec_type",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    data = json.loads(run.stdout)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    return {
        "duration": float(data["format"]["duration"]),
        "width": video["width"],
        "height": video["height"],
        "has_audio": any(s["codec_type"] == "audio" for s in data["streams"]),
        "creation_time": data["format"]["tags"]["creation_time"],
    }


def historical_sources(root: Path) -> list[dict]:
    state = root / "data/state.sqlite3"
    checksums = {r["upload_id"]: r["source_sha256"] for r in read(root / INVENTORY)}
    result = []
    with closing(sqlite3.connect(state.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for upload, name, recorded, provenance, state, size in db.execute(
            "SELECT id, filename, recorded_at, recorded_at_source, status, size FROM uploads"
        ):
            day = (recorded or "")[:10]
            if day not in ARCHIVE_DAYS or state != "completed":
                continue
            path = (root / "data/uploads" / (upload + ".mp4")).resolve()
            stat = path.stat()
            media = metadata(path)
            captured = datetime.fromisoformat(recorded)
            file_created = datetime.fromisoformat(media["creation_time"]).replace(tzinfo=None)
            if (
                size != stat.st_size
                or provenance != "filename"
                or file_created.date() != captured.date()
                or not -5 <= (file_created - captured).total_seconds() - media["duration"] <= 45
            ):
                raise ValueError(f"Unverified archive capture date or file size: {name}")
            sha = digest(path)
            if sha != checksums[upload]:
                raise ValueError(
                    f"Archive bytes disagree with the earlier real-source receipt: {name}"
                )
            result.append(
                {
                    "video_id": "v_" + sha,
                    "upload_id": upload,
                    "video_path": str(path),
                    "sha256": sha,
                    "size": size,
                    "mtime_ns": stat.st_mtime_ns,
                    "duration": media["duration"],
                    "metadata": media,
                    "filename": name,
                    "session_id": "capture-day-" + day.replace("-", ""),
                    "session_basis": "studio_original_filename_and_mp4_creation_time",
                    "origin": "studio_archive",
                    "recorded_at": recorded,
                    "recorded_end_est": (
                        captured + timedelta(seconds=media["duration"])
                    ).isoformat(),
                }
            )
    if len(result) != 3 or len({r["session_id"] for r in result}) != 2:
        raise ValueError(
            "Three verified Studio originals across two additional sessions are required"
        )
    return result


def source_manifest(root: Path) -> dict:
    frozen = prior.load(root)
    path = root / WORK / "source_manifest.json"
    if path.is_file():
        value = read(path)
        if value["prior_archive_sha256"] != frozen["archive_sha256"]:
            raise ValueError("The seven-film V4 source archive changed")
        for source in value["sources"].values():
            prior.original(source)
        return value
    sources = {
        key: dict(source, origin="v4_anchor", filename=Path(source["video_path"]).name)
        for key, source in frozen["sources"].items()
    }
    if set(r["session_id"].removeprefix("capture-day-") for r in sources.values()) != ORIGINAL_DAYS:
        raise ValueError("The original study must retain all three original capture groups")
    extras = historical_sources(root)
    for original in extras:
        key = original["video_id"]
        if key in sources:
            raise ValueError("An archival original duplicates the prior corpus")
        sources[key] = original
    sessions = defaultdict(list)
    for key, source in sorted(sources.items()):
        sessions[source["session_id"]].append(key)
    if len(sessions) != 5:
        raise ValueError("Genuine five-session validation needs five independent capture groups")
    result = {
        "schema": "tt_v5_capture_day_loso_1",
        "prior_archive_sha256": frozen["archive_sha256"],
        "sources": sources,
        "sessions": dict(sorted(sessions.items())),
        "basis": "All cameras and videos on a capture day are kept in a single fold.",
    }
    save(path, result)
    return result


def folds(records: list[dict], manifest: dict):
    membership = {video: s for s, videos in manifest["sessions"].items() for video in videos}
    if len(membership) != sum(map(len, manifest["sessions"].values())):
        raise ValueError("A source cannot appear in multiple session groups")
    for row in records:
        if membership[row["video_id"]] != row["session_id"]:
            raise ValueError("Reference row is incompatible with the frozen session manifest")
    for group in manifest["sessions"]:
        holdout = [i for i, row in enumerate(records) if row["session_id"] == group]
        train = [i for i, row in enumerate(records) if row["session_id"] != group]
        if not train or not holdout:
            raise ValueError(f"Capture group has no labeled observations: {group}")
        yield group, train, holdout
