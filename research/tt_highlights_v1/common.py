"""File layout and crash-safe output for this three-recording experiment."""

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data/experiments/tt-highlights-v1"
OLD = ROOT / "data/experiments/drive-20261129"
STAGING = ROOT / "staging/chunks"
DATASET = ROOT / "dataset/tt_highlights_v1.jsonl"
REPORTS = ROOT / "reports"
FPS = 12
SOL = os.environ.get("TT_DISTILL_SOL_MODEL", "").strip() or "teacher-sol"
ASTRA = os.environ.get("TT_DISTILL_ASTRA_MODEL", "").strip() or "teacher-astra"
if SOL == ASTRA:
    raise ValueError("Sol and Astra must use different teacher model IDs")
_pinned_manifest = os.environ.get("TT_DISTILL_PINNED_MANIFEST")
PINNED = (
    {key: tuple(value) for key, value in json.loads(Path(_pinned_manifest).read_text()).items()}
    if _pinned_manifest
    else {}
)


def read(path):
    return json.loads(path.read_text())


def write_text(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        "w", prefix="." + path.stem + ".", suffix=".tmp", dir=path.parent, delete=False
    ) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path, name="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, name).hexdigest()


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


def default_inputs():
    folder = ROOT / "input_videos"
    return folder if folder.is_dir() else OLD / "input_videos"


def identity(item):
    """Stable source-local key used by manifests and immutable inference receipts."""
    return item["video_id"], item.get("source_chunk_id", item["chunk_id"])


def dataset_id(video, local_id):
    """A globally unique chunk ID that can be resolved without knowing manifest order."""
    return f"{video}_{local_id}"
