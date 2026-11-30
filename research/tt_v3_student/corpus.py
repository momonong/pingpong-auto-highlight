"""Frozen identities and split boundaries for the V3 student experiment."""

import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from research.tt_highlights_v1.common import digest, read, write_text

ARCHIVE = Path("data/checkpoints/tt-distill-v3-38c27b4e2ba6.zip")
V3 = Path("data/experiments/tt-full-corpus-v3")
SOL = "gpt-6.2-sol"
ASTRA = "gpt-6.2-astra"
FEATURE_VERSION = "v3-student-audio-flow-1"


def jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def save_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    write_text(path, text)


def load(root: Path) -> dict:
    path = root / ARCHIVE
    receipt = read(path.with_suffix(".json"))
    if path.stat().st_size != receipt["bytes"] or digest(path) != receipt["sha256"]:
        raise ValueError("V3 checkpoint integrity check failed")
    with ZipFile(path) as frozen:
        plan = json.loads(frozen.read(str(V3 / "plan.json")))
        split = json.loads(frozen.read(str(V3 / "session_partition.json")))
        base = [
            json.loads(line) for line in frozen.read("dataset/tt_distill_v1.jsonl").splitlines()
        ]
        rows = {
            key: [json.loads(line) for line in frozen.read(f"dataset/{key}.jsonl").splitlines()]
            for key in ("train", "val")
        }
    items = {item["chunk_id"]: item for item in plan["items"]}
    sources = {source["video_id"]: source for source in plan["sources"]}
    membership = {
        vid: side
        for sess in split["sessions"].values()
        for vid in sess["videos"]
        for side in [sess["split"]]
    }
    if len(sources) != 7 or len(items) != len(plan["items"]) or sources.keys() != membership.keys():
        raise ValueError("Unexpected V3 source or window membership")
    base_keys = {(row["chunk_id"], row["model_tier"]) for row in base}
    if len(base_keys) != len(base):
        raise ValueError("V3 has duplicate teacher rows")
    seen = set()
    for key, expected in (("train", 469), ("val", 198)):
        if len(rows[key]) != expected:
            raise ValueError("Unexpected held-out or training size")
        for row in rows[key]:
            chunk = row["chunk_id"]
            item = items[chunk]
            if (
                chunk in seen
                or (chunk, row["model_tier"]) not in base_keys
                or type(row["is_rally"]) is not bool
                or row["video_id"] != item["video_id"]
                or row["timestamps"] != item["timestamps"]
                or row["session_id"] != item["session_id"]
                or membership[row["video_id"]] != key
                or row["source_sha256"] != sources[row["video_id"]]["sha256"]
            ):
                raise ValueError(f"Invalid frozen window {chunk}")
            seen.add(chunk)
    for item in items.values():
        source = sources[item["video_id"]]
        start, end = item["timestamps"]["start"], item["timestamps"]["end"]
        if (
            not 0 <= start < end <= source["duration"] + 0.3
            or item["source_sha256"] != source["sha256"]
            or item["session_id"] != source["session_id"]
        ):
            raise ValueError("Plan source and interval disagree")
    return {
        "archive_sha256": receipt["sha256"],
        "items": items,
        "sources": sources,
        "base": base,
        "split": rows,
        "membership": membership,
        "validation_session": split["validation_session"],
    }


def original(source: dict, *, verify_bytes: bool = False) -> Path:
    path = Path(source["video_path"])
    info = path.stat()
    identity = (info.st_size, info.st_mtime_ns)
    if identity != (source["size"], source["mtime_ns"]):
        raise ValueError(f"Original differs from frozen source {source['video_id']}")
    if verify_bytes:
        value = digest(path)
        again = path.stat()
        if value != source["sha256"] or identity != (again.st_size, again.st_mtime_ns):
            raise ValueError(f"Original changed during validation: {source['video_id']}")
    return path


def split_counts(corpus: dict) -> dict:
    return {
        key: dict(Counter("rally" if r["is_rally"] else "non_rally" for r in rows))
        for key, rows in corpus["split"].items()
    }
