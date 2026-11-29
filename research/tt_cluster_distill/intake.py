"""Discover complete recordings in input directories and an optional private Drive folder."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from research.tt_highlights_v1.common import save

EXT = {".mp4", ".mov"}
PART = re.compile(r"(?:^|[._-])(?:part|partial|tmp|uploading|download|crdownload)(?:$|[._-])", re.I)


def supported(path):
    return (
        path.suffix.lower() in EXT
        and not any(p.startswith(".") for p in path.parts)
        and not PART.search(path.name)
    )


def connect(work):
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(work / "intake.sqlite", timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS seen (location TEXT PRIMARY KEY, sig TEXT NOT NULL,"
        " since REAL NOT NULL, scan REAL NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS verified (location TEXT PRIMARY KEY, sig TEXT NOT NULL,"
        " record TEXT NOT NULL)"
    )
    return db


def steady(db, location, sig, settle):
    stamp = time.time()
    prev = db.execute("SELECT sig,since,scan FROM seen WHERE location=?", (location,)).fetchone()
    since = prev[1] if prev and prev[0] == sig else stamp
    with db:
        db.execute("INSERT OR REPLACE INTO seen VALUES (?,?,?,?)", (location, sig, since, stamp))
    return bool(prev and prev[0] == sig and stamp > prev[2] and stamp - since >= settle)


def listing(remote, folder):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", remote) or not re.fullmatch(r"[A-Za-z0-9_-]+", folder):
        raise ValueError("Invalid Drive selection")
    result = subprocess.run(
        [
            "rclone",
            "lsjson",
            remote + ":",
            "--drive-root-folder-id",
            folder,
            "--recursive",
            "--files-only",
            "--hash-type",
            "MD5",
            "--contimeout",
            "8s",
            "--timeout",
            "30s",
            "--retries",
            "2",
            "--low-level-retries",
            "2",
            "--log-level",
            "ERROR",
        ],
        capture_output=True,
        text=True,
        timeout=135,
        check=True,
    )
    return {
        v["ID"]: v for v in json.loads(result.stdout) if v.get("ID") and supported(Path(v["Path"]))
    }


def signature(item):
    return json.dumps(
        [item["Size"], item["ModTime"], item.get("Hashes", {}).get("md5")], separators=(",", ":")
    )


def fingerprints(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 * 1024 * 1024):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def stat_key(path):
    s = path.stat()
    return f"{s.st_dev}:{s.st_ino}:{s.st_size}:{s.st_mtime_ns}:{s.st_ctime_ns}"


def writable_inodes(paths):
    wanted = set()
    for p in paths:
        try:
            s = p.stat()
            wanted.add((s.st_dev, s.st_ino))
        except FileNotFoundError:
            pass
    active = set()
    for fdroot in Path("/proc").glob("[0-9]*/fd"):
        try:
            for fd in fdroot.iterdir():
                try:
                    s = fd.stat()
                    k = (s.st_dev, s.st_ino)
                    if k in wanted:
                        info = (fdroot.parent / "fdinfo" / fd.name).read_text()
                        match = re.search(r"^flags:\s*([0-7]+)", info, re.M)
                        if match and (int(match.group(1), 8) & os.O_ACCMODE) in (
                            os.O_WRONLY,
                            os.O_RDWR,
                        ):
                            active.add(k)
                except OSError:
                    continue
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return active


def probe(path):
    prop = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,width,height,duration,avg_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        ).stdout
    )
    video = next(
        s for s in prop["streams"] if s["codec_type"] == "video" and int(s.get("width", 0)) > 0
    )
    duration = float(video.get("duration") or prop["format"]["duration"])
    if not 0 < duration < 7 * 86400:
        raise ValueError("No finite playable video duration")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-ss",
        str(max(0, duration - 2.5)),
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-progress",
        "pipe:1",
        "-f",
        "null",
        "-",
    ]
    tail = subprocess.run(command, capture_output=True, text=True, check=True, timeout=100)
    if not any(int(n) > 0 for n in re.findall(r"^frame=(\d+)\s*$", tail.stdout, re.M)):
        raise ValueError("Missing decodable pictures at the declared end")
    return {
        "duration": duration,
        "width": video["width"],
        "height": video["height"],
        "has_audio": any(s["codec_type"] == "audio" for s in prop["streams"]),
    }


def verify_local(db, path, expected=None, known_hashes=None):
    key, loc = stat_key(path), str(path)
    cached = db.execute(
        "SELECT record FROM verified WHERE location=? AND sig=?", (loc, key)
    ).fetchone()
    if cached:
        item = json.loads(cached[0])
        if not expected or expected == item["md5"]:
            return item
    meta = probe(path)
    md5, sha = known_hashes or fingerprints(path)
    if (expected and expected != md5) or stat_key(path) != key:
        raise ValueError("Source changed during verification")
    item = dict(
        video_path=loc,
        video_id="v_" + sha,
        md5=md5,
        sha256=sha,
        size=path.stat().st_size,
        metadata=meta,
    )
    with db:
        db.execute("INSERT OR REPLACE INTO verified VALUES (?,?,?)", (loc, key, json.dumps(item)))
    return item


def sync_listed_file(db, work, sync_from, item, settle):
    """Import only a completed local file that matches a catalog entry byte for byte."""
    name = item["Name"]
    if name != Path(name).name or not supported(Path(name)):
        return None
    expected = item["Hashes"]["md5"]
    for directory in sync_from:
        source = Path(directory).expanduser().resolve() / name
        if source.is_symlink() or not source.is_file() or source.stat().st_size != item["Size"]:
            continue
        before = stat_key(source)
        if not steady(db, "mirror:" + str(source), before, settle) or writable_inodes([source]):
            continue
        # Use a content-specific directory so same-name exports can coexist across revisions.
        destination = work / "inbox" / expected / name
        if destination.exists():
            # An existing path is admitted by the ordinary scan, including its writer check.
            continue
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with NamedTemporaryFile(dir=destination.parent, prefix=".sync-") as temporary:
            with source.open("rb") as original:
                shutil.copyfileobj(original, temporary, length=4 << 20)
            temporary.flush()
            os.fsync(temporary.fileno())
            path = Path(temporary.name)
            hashes = fingerprints(path)
            if stat_key(source) != before or hashes[0] != expected:
                continue
            probe(path)
            os.link(path, destination)
        result = verify_local(db, destination, expected=expected, known_hashes=hashes)
        steady(db, "local:" + str(destination), stat_key(destination), settle)
        return result
    return None


def scan(work, input_dirs, remote=None, folder=None, settle=30, sync_from=()):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (work / ".intake.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _scan(work, input_dirs, remote, folder, settle, sync_from)


def _scan(work, input_dirs, remote, folder, settle, sync_from):
    db = connect(work)
    ready, pending, errors = [], [], []
    try:
        paths = {}
        for directory in input_dirs:
            root = Path(directory).resolve()
            if not root.is_dir():
                errors.append({"source": str(root), "reason": "input_directory_absent"})
                continue
            for path in root.rglob("*"):
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and supported(path.relative_to(root))
                    and path.resolve().is_relative_to(root)
                ):
                    paths[str(path)] = path
        active = writable_inodes(paths.values())
        for loc, p in sorted(paths.items()):
            try:
                key = stat_key(p)
                settled = steady(db, "local:" + loc, key, settle)
                s = p.stat()
                if (
                    s.st_size <= 0
                    or not settled
                    or time.time() - s.st_mtime < settle
                    or (s.st_dev, s.st_ino) in active
                ):
                    pending.append({"source": loc, "reason": "writing_or_settling"})
                    continue
                ready.append(verify_local(db, p))
            except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
                errors.append({"source": loc, "reason": type(exc).__name__ + ": " + str(exc)[:250]})
        if remote and folder:
            try:
                remote_items = listing(remote, folder)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                remote_items = {}
                errors.append({"source": "drive_folder", "reason": type(exc).__name__})
            # The workstation has a metadata-only Drive grant. Local sync supplies the bytes.
            remote_versions = defaultdict(set)
            for item in remote_items.values():
                remote_versions[item["Name"]].add((item["Size"], item.get("Hashes", {}).get("md5")))
            verified = []
            for source in ready:
                versions = remote_versions.get(Path(source["video_path"]).name)
                if versions and (source["size"], source["md5"]) not in versions:
                    pending.append(
                        {
                            "source": source["video_path"],
                            "reason": "awaiting_matching_drive_revision",
                        }
                    )
                else:
                    verified.append(source)
            ready = verified
            for rid, item in sorted(remote_items.items()):
                try:
                    if (
                        not steady(db, "drive:" + rid, signature(item), settle)
                        or item["Size"] <= 0
                        or not item.get("Hashes", {}).get("md5")
                    ):
                        pending.append(
                            {"source": item["Name"], "reason": "drive_revision_settling"}
                        )
                        continue
                    matched = next(
                        (
                            r
                            for r in ready
                            if r["md5"] == item["Hashes"]["md5"] and r["size"] == item["Size"]
                        ),
                        None,
                    )
                    if not matched and sync_from:
                        matched = sync_listed_file(db, work, sync_from, item, settle)
                        if matched:
                            ready.append(matched)
                    if matched:
                        matched.update(drive_file_id=rid, drive_revision=signature(item))
                    else:
                        pending.append(
                            {
                                "source": item["Name"],
                                "drive_file_id": rid,
                                "size": item["Size"],
                                "md5": item["Hashes"]["md5"],
                                "reason": "awaiting_local_sync",
                            }
                        )
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    StopIteration,
                    subprocess.SubprocessError,
                ) as exc:
                    errors.append(
                        {
                            "source": item["Name"],
                            "reason": type(exc).__name__ + ": " + str(exc)[:250],
                        }
                    )
        by_hash = defaultdict(list)
        for item in ready:
            by_hash[item["sha256"]].append(item)
        merged = []
        for group in by_hash.values():
            selected = group[0].copy()
            selected["aliases"] = [r["video_path"] for r in group]
            for r in group:
                if r.get("drive_file_id"):
                    selected.update({k: r[k] for k in ("drive_file_id", "drive_revision")})
            merged.append(selected)
        result = {
            "utc": datetime.now(UTC).isoformat(),
            "sources": sorted(merged, key=lambda s: s["video_id"]),
            "pending": pending,
            "errors": errors,
        }
        save(work / "intake_latest.json", result)
        return result
    finally:
        db.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--input-dir", action="append", default=[])
    ap.add_argument("--remote")
    ap.add_argument("--folder")
    ap.add_argument("--settle", type=float, default=30)
    ap.add_argument("--twice", action="store_true")
    v = ap.parse_args()
    os.umask(0o077)
    for n in range(2 if v.twice else 1):
        out = scan(v.work, v.input_dir, v.remote, v.folder, v.settle)
        print(
            json.dumps(
                {
                    "ready": len(out["sources"]),
                    "pending": len(out["pending"]),
                    "errors": out["errors"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if v.twice and n == 0:
            time.sleep(max(1, v.settle))
