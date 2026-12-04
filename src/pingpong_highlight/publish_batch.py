"""Install verified, locally rendered Studio 1.8.2 jobs into one existing owner's workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from pingpong_highlight.auth import normalize_username
from pingpong_highlight.db import Database, StateConflict

_SOURCE = re.compile(r"[0-9a-f]{64}")
_POINT = re.compile(r"point_[0-9]{3,}_rank_[0-9]{2,}\.mp4")
_VERSION = "1.8.2"
_RELEASE = "e10de21a8acdf38d27f6ee57fa5a3f291f62cf00"
_WEIGHTS = "c1824e696aec64495eab1d44f5381b05367d5644dede8630c0be168238e8d17e"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def checked(path: Path, expected: str) -> None:
    if not regular(path) or sha(path) != expected:
        raise ValueError("Media bytes disagree with the receipt")


@dataclass(frozen=True)
class Prepared:
    path: Path
    source: Path
    filename: str
    source_sha: str
    recording_date: str
    result: dict[str, Any]
    artifacts: dict[str, str]

    @classmethod
    def read(cls, path: Path) -> Prepared:
        if path.name != "receipt.json" or not regular(path):
            raise ValueError("Expected a finished source receipt.json")
        receipt = json.loads(path.read_bytes())
        source = receipt["source"]
        runtime = receipt["runtime"]
        if (
            runtime["studio_version"] != _VERSION
            or runtime["release_commit"] != _RELEASE
            or runtime["model_weights_sha256"].get("v5_5_scene_ranker.npz") != _WEIGHTS
        ):
            raise ValueError("Expected a Studio 1.8.2 run with the verified V5.5 weights")
        source_sha = source["source_sha256"]
        if not _SOURCE.fullmatch(source_sha):
            raise ValueError("Invalid source digest")
        if path.parent.name != source_sha[:8]:
            raise ValueError("Expected the processor's finalized per-source directory")
        day = date.fromisoformat(source["capture_day"]).isoformat()
        filename = source["source_name"]
        if (
            not filename
            or filename != Path(filename).name
            or "\\" in filename
            or not filename.isprintable()
            or Path(filename).suffix.lower() != ".mp4"
        ):
            raise ValueError("Expected an original MP4 display filename")
        raw = Path(source["source_path"])
        if not raw.is_absolute() or not regular(raw):
            raise ValueError("Original is not an absolute regular file")
        artifacts, roles = {}, {}
        points = 0
        for entry in receipt["files"]:
            name, role = entry["file"], entry["role"]
            if not (
                (role == "analysis" and name == "analysis.json")
                or (role == "reel" and name == "best_points_reel.mp4")
                or (role == "point" and _POINT.fullmatch(name))
            ):
                raise ValueError("Unexpected output role or filename")
            if name in artifacts or not _SOURCE.fullmatch(entry["sha256"]):
                raise ValueError("Duplicate artifact or invalid artifact digest")
            asset = path.parent / name
            if role != "analysis" and (
                entry["complete_av_decode"] is not True or asset.stat().st_size != entry["bytes"]
            ):
                raise ValueError("Expected a fully decoded media receipt")
            checked(asset, entry["sha256"])
            artifacts[name], roles[name] = entry["sha256"], role
            points += role == "point"
        if "analysis.json" not in artifacts:
            raise ValueError("Missing verified analysis")
        analysis = (path.parent / "analysis.json").read_bytes()
        if hashlib.sha256(analysis).hexdigest() != artifacts["analysis.json"]:
            raise ValueError("Analysis changed during verification")
        result = json.loads(analysis)
        files = result["files"]
        if (
            result["source_name"] != filename
            or result["media"]["path"] != filename
            or abs(result["media"]["duration"] - source["source_duration_seconds"]) > 0.02
            or result["algorithm_version"] != receipt["algorithm_version"]
            or result.get("scene_model", {}).get("model_version") != receipt["scene_model"]
            or result["summary"] != receipt["summary"]
            or len(files) != len(roles)
            or {f["name"]: f["kind"] for f in files} != roles
            or points != len(result["points"])
            or points != result["summary"]["point_count"]
        ):
            raise ValueError("Analysis and source receipt disagree")
        reel = "best_points_reel.mp4" if points else None
        status = "ready-for-mobile-owner" if points else "studio-completed-with-no-selected-reel"
        if (
            receipt["formatted_reel"] != reel
            or receipt["status"] != status
            or (("best_points_reel.mp4" in artifacts) != bool(points))
        ):
            raise ValueError("Source does not have a complete set of Studio outputs")
        checked(raw, source_sha)
        return cls(path, raw, filename, source_sha, day, result, artifacts)


def read_db(root: Path) -> sqlite3.Connection:
    path = root / "state.sqlite3"
    if not regular(path):
        raise ValueError("Existing workspace database required")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def resolve_owner(root: Path, *, owner_id: str | None, username: str | None) -> str:
    if bool(owner_id) == bool(username):
        raise ValueError("Select one existing owner by ID or username")
    column, value = (
        ("id", owner_id) if owner_id else ("username", normalize_username(username or ""))
    )
    with closing(read_db(root)) as conn:
        owner = conn.execute(
            f"SELECT id FROM users WHERE {column} = ? AND active = 1", (value,)
        ).fetchone()
    if owner is None:
        raise ValueError("Selected workspace owner is missing or inactive")
    return owner["id"]


def identity(owner: str, digest: str, kind: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"highlightcraft/local-batch/{owner}/{digest}/{kind}").hex


def matches(files: dict[str, str], directory: Path) -> bool:
    if directory.is_symlink() or not directory.is_dir():
        return False
    return all(regular(directory / n) and sha(directory / n) == h for n, h in files.items())


def existing(root: Path, owner: str, item: Prepared, upload_id: str, job_id: str) -> str | None:
    expected = dict(item.result, recording_date=item.recording_date)
    with closing(read_db(root)) as conn:
        rows = conn.execute(
            """SELECT u.id AS upload_id, u.filename, u.path, j.id, j.result_json,
                      j.status, u.status AS upload_status, u.job_id AS linked_job_id
               FROM uploads u JOIN jobs j ON j.upload_id=u.id
               WHERE u.user_id = ? AND (u.size = ? OR u.id = ? OR j.id = ?)
               ORDER BY (j.id = ?) DESC, j.created_at, j.id""",
            (owner, item.source.stat().st_size, upload_id, job_id, job_id),
        ).fetchall()
    for row in rows:
        managed = row["id"] == job_id or row["upload_id"] == upload_id
        if managed and (row["id"] != job_id or row["upload_id"] != upload_id):
            raise StateConflict("Previously published workspace identifiers have changed")
        source = Path(row["path"])
        job_dir = root / "outputs" / row["id"]
        same = (
            row["status"] == row["upload_status"] == "completed"
            and row["linked_job_id"] == row["id"]
            and row["filename"] == item.filename
            and row["result_json"]
            and json.loads(row["result_json"]) in (item.result, expected)
            and source.parent == root / "uploads"
            and regular(source)
            and sha(source) == item.source_sha
            and _valid_job_id(row["id"])
            and matches(item.artifacts, job_dir)
        )
        if same:
            return row["id"]
        if managed:
            raise StateConflict("Previously published source or completed results have changed")
    return None


def previous_publication(root: Path, owner: str, source_key: str) -> str | None:
    with closing(read_db(root)) as conn:
        # A dry run may inspect a workspace that has not run the new SQLite migration yet.
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='local_batch_publications'"
        ).fetchone():
            return None
        row = conn.execute(
            "SELECT job_id FROM local_batch_publications WHERE user_id=? AND source_key=?",
            (owner, source_key),
        ).fetchone()
    return row[0] if row else None


def _valid_job_id(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{32}", value))


def sync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def copy_checked(source: Path, dest: Path, expected: str) -> None:
    with source.open("rb") as reader, dest.open("xb") as writer:
        shutil.copyfileobj(reader, writer, length=4 * 1024**2)
        writer.flush()
        os.fsync(writer.fileno())
    checked(dest, expected)


def prepare_copy(source: Path, pending: Path, digest: str) -> None:
    # Publish only verified bytes. Retry keeps complete private copies after an interruption.
    if pending.is_symlink() or (pending.exists() and not regular(pending)):
        raise StateConflict("Unexpected private staging entry")
    if pending.exists():
        if sha(pending) == digest:
            return
        pending.unlink()
    copy_checked(source, pending, digest)


@contextmanager
def source_lock(directory: Path) -> Iterator[None]:
    # The operator runs on the Linux Studio host. Per-source flock also releases after a crash.
    import fcntl

    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or not directory.is_dir():
        raise StateConflict("Invalid workspace lock directory")
    with open(
        directory / "publish.lock", "a", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW, 0o600)
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def install_files(root: Path, item: Prepared, upload_id: str, job_id: str) -> Path:
    original = root / "uploads" / (upload_id + ".mp4")
    directory = root / "outputs" / job_id
    if original.exists() or original.is_symlink():
        checked(original, item.source_sha)
    else:
        # A crash can leave only this owner/source's private partial beside the target.
        temp = original.with_name("." + upload_id + ".batch-partial")
        prepare_copy(item.source, temp, item.source_sha)
        os.link(temp, original)
        sync_dir(original.parent)
    temp = original.with_name("." + upload_id + ".batch-partial")
    if regular(temp):
        temp.unlink()
    if directory.exists() or directory.is_symlink():
        if not matches(item.artifacts, directory) or {p.name for p in directory.iterdir()} != set(
            item.artifacts
        ):
            raise StateConflict("A different output generation already occupies the target")
    else:
        output = directory.with_name("." + job_id + ".batch-partial")
        output.mkdir(mode=0o700, exist_ok=True)
        if (
            output.is_symlink()
            or not output.is_dir()
            or set(p.name for p in output.iterdir()) - set(item.artifacts)
        ):
            raise StateConflict("Unexpected files in the private staging directory")
        for name, digest in item.artifacts.items():
            prepare_copy(item.path.parent / name, output / name, digest)
        sync_dir(output)
        output.rename(directory)
        sync_dir(directory.parent)
    return original


def publish(root: Path, owner: str, item: Prepared, *, apply: bool) -> dict[str, Any]:
    root = root.resolve(strict=True)
    for part in ("uploads", "outputs", "work"):
        directory = root / part
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Existing, regular Studio storage directories required")
    owner = resolve_owner(root, owner_id=owner, username=None)
    upload_id = identity(owner, item.source_sha, "upload")
    job_id = identity(owner, item.source_sha, "job")
    summary = {
        "source_name": item.filename,
        "recording_date": item.recording_date,
        "point_count": len(item.result["points"]),
        "has_reel": "best_points_reel.mp4" in item.artifacts,
    }
    lock_dir = root / "work" / (".batch-" + job_id)
    with source_lock(lock_dir) if apply else nullcontext():
        match = existing(root, owner, item, upload_id, job_id)
        prior = previous_publication(root, owner, job_id)
        if prior and prior != match:
            raise StateConflict("A previously published job was removed or changed")
        if not match:
            with closing(read_db(root)) as conn:
                stale = conn.execute(
                    "SELECT 1 FROM cleanup_queue WHERE path IN (?, ?) LIMIT 1",
                    (str(root / "uploads" / (upload_id + ".mp4")), str(root / "outputs" / job_id)),
                ).fetchone()
                if stale:
                    raise StateConflict("Workspace cleanup is still pending for this source")
        if not apply:
            return summary | {
                "action": "would-reuse" if match else "would-register",
                "job_id": match or job_id,
            }
        database = Database(root / "state.sqlite3")
        if match:
            if not prior:
                database.remember_completed_publication(job_id, match, owner)
            action = "reused"
        else:
            path = install_files(root, item, upload_id, job_id)
            _, job = database.register_completed_upload(
                upload_id,
                item.filename,
                path.stat().st_size,
                "video/mp4",
                path,
                user_id=owner,
                prepared_job=(job_id, dict(item.result, recording_date=item.recording_date)),
            )
            match, action = job.id, "registered"
        return summary | {"action": action, "job_id": match}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--owner-id")
    group.add_argument("--owner", help="Active workspace username")
    parser.add_argument("--apply", action="store_true", help="Publish; default is read-only")
    parser.add_argument("receipts", nargs="+", type=Path, help="Finalized per-source receipt.json")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        root = args.data_dir.resolve(strict=True)
        owner = resolve_owner(root, owner_id=args.owner_id, username=args.owner)
        for receipt in args.receipts:
            print(
                json.dumps(
                    publish(root, owner, Prepared.read(receipt), apply=args.apply),
                    ensure_ascii=False,
                ),
                flush=True,
            )
    except (ValueError, KeyError, TypeError, OSError, StateConflict, sqlite3.Error) as error:
        reason = error.strerror if isinstance(error, OSError) else str(error)
        print(f"Batch publication stopped: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
