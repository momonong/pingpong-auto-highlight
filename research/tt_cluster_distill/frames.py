"""Extract and verify distinct JPEG evidence at actual original-video timestamps."""

import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.tt_highlights_v1.common import digest, read, save
from research.tt_highlights_v1.media import cv2

SCALE = (
    "scale=w='trunc(iw*sar*min(512/(iw*sar),512/ih)/2)*2':"
    "h='trunc(ih*min(512/(iw*sar),512/ih)/2)*2',"
    "setsar=1,pad=512:512:(ow-iw)/2:(oh-ih)/2:color=black"
)
EVIDENCE_PIXELS = frozenset({512, 640, 768, 1024})


def _ffprobe(path: Path, entries: str, *additional: str) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        *additional,
        "-show_entries",
        entries,
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.run(command, check=True, capture_output=True).stdout)


def _original_index(path: Path, sha256: str, work: Path) -> dict:
    record = work / "frame_indexes" / f"{sha256}.json"
    if record.is_file():
        index = read(record)
        if index["source_sha256"] != sha256:
            raise ValueError(f"Original index identity mismatch: {record}")
        return index
    probed = _ffprobe(
        path,
        "packet=pts,flags:stream=time_base,nb_frames:format=format_name,start_time",
        "-show_packets",
    )
    stream = probed["streams"][0]
    container = probed["format"]
    packets = probed.get("packets", [])
    frames_hint = str(stream.get("nb_frames", "0"))
    # MP4 family stores one encoded video sample per packet. Use the decode path
    # when sample cardinality or timestamp coverage cannot establish that mapping.
    trustworthy = (
        "mp4" in container["format_name"].split(",")
        and frames_hint.isdecimal()
        and int(frames_hint) == len(packets)
        and all("pts" in packet for packet in packets)
    )
    if trustworthy:
        timestamps = [packet["pts"] for packet in packets if "D" not in packet.get("flags", "")]
        method = "FFprobe MP4 sample PTS sorted in presentation order"
    else:
        decoded = _ffprobe(path, "frame=best_effort_timestamp", "-show_frames").get("frames", [])
        timestamps = [
            frame["best_effort_timestamp"] for frame in decoded if "best_effort_timestamp" in frame
        ]
        method = "FFprobe software-decoded frames sorted in presentation order"
    if not timestamps:
        raise ValueError(f"No original presentation timestamps: {path}")
    index = {
        "source_sha256": sha256,
        "time_base": stream["time_base"],
        "time_origin_sec": container.get("start_time", "0.0"),
        "pts": sorted(set(timestamps)),
        "discarded_duplicate_pts": len(timestamps) - len(set(timestamps)),
        "method": method,
    }
    save(record, index)
    return index


def _select_frames(
    times: np.ndarray,
    n: int,
    point: float | None,
    gap: dict | None,
    dense: dict | None = None,
    sample_times: list[float] | None = None,
) -> tuple[list[int], int | None]:
    count = len(times)
    if not count:
        return [], None
    desired = min(n, count)
    if sample_times is not None:
        targets = np.asarray(sample_times, dtype=float)
        if (
            len(targets) != desired
            or not np.isfinite(targets).all()
            or np.any(np.diff(targets) <= 0)
            or not times[0] - 0.05 <= targets[0] <= targets[-1] <= times[-1] + 0.05
        ):
            raise ValueError("Invalid explicit original frame targets")
    elif dense is None or desired < 4:
        targets = np.linspace(times[0], times[-1], desired)
    else:
        start, end = dense["start"], dense["end"]
        if not times[0] - 0.05 < start < end < times[-1] + 0.05:
            raise ValueError("The dense review interval is outside the original window")
        targets = np.r_[times[0], np.linspace(start, end, desired - 2), times[-1]]
    offsets = []
    for i, target in enumerate(targets):
        left = offsets[-1] + 1 if offsets else 0
        right = count - desired + i
        higher = int(np.searchsorted(times, target))
        before = max(left, min(right, higher - 1))
        after = max(left, min(right, higher))
        closer = min((before, after), key=lambda j: abs(times[j] - target))
        offsets.append(closer)
    point_index = None
    if point is not None:
        eligible = np.arange(count)
        if gap:
            inside = np.flatnonzero((times >= gap["start"]) & (times < gap["end"]))
            if len(inside):
                eligible = inside
        point_index = int(eligible[np.abs(times[eligible] - point).argmin()])
        if point_index not in offsets:
            nearest = min(range(desired), key=lambda k: abs(times[offsets[k]] - times[point_index]))
            offsets[nearest] = point_index
    return sorted(offsets), point_index


def _extract(
    source: Path,
    seek: float,
    end: float,
    pts: list[int],
    time_base: str,
    destination: Path,
    pixels: int = 512,
) -> list[Path]:
    expr = "+".join(f"eq(pts,{value})" for value in pts)
    scale = SCALE.replace("512", str(pixels))
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "info",
        "-nostats",
        "-xerror",
        "-ss",
        f"{seek:.9f}",
        "-t",
        f"{end - seek + 1:.9f}",
        "-copyts",
        "-threads",
        "2",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "1",
        "-vf",
        # Record original PTS in showinfo. Give JPEGs an independent sequence
        # clock so the encoder cannot collapse adjacent source timestamps.
        f"select='{expr}',showinfo,{scale},settb=1/25,setpts=N",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(len(pts)),
        "-q:v",
        "3",
        "-threads:v",
        "1",
        str(destination / "%02d.jpg"),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    actual = list(map(int, re.findall(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", result.stderr)))
    actual_tb = re.search(r"config in time_base:\s*([0-9]+/[0-9]+)", result.stderr)
    if (
        result.returncode
        or actual != pts
        or not actual_tb
        or Fraction(actual_tb[1]) != Fraction(time_base)
    ):
        raise RuntimeError(
            f"Original frame evidence mismatch for {source.name} at {seek:.3f}s. "
            f"Expected PTS {pts}, decoded {actual}.\n{result.stderr[-3000:]}"
        )
    paths = [destination / f"{i:02d}.jpg" for i in range(1, len(actual) + 1)]
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None or frame.shape[:2] != (pixels, pixels):
            raise RuntimeError(f"JPEG evidence missing or invalid at {path}")
    return paths


def prepare_frames(item: dict, n: int, work: Path) -> tuple[dict, list[Path]]:
    """Return verified original-frame evidence, with a shortfall when fewer frames exist."""
    if not isinstance(n, int) or not 1 <= n <= 99:
        raise ValueError("Expected a positive frame count from 1 through 99")
    pixels = item.get("review_pixels", 512)
    if type(pixels) is not int or pixels not in EVIDENCE_PIXELS:
        raise ValueError("Invalid evidence image resolution")
    work = Path(work)
    path = Path(item["video_path"])
    source = path.stat()
    expected = (
        item.get("source_size", source.st_size),
        item.get("source_mtime_ns", source.st_mtime_ns),
    )
    if expected != (source.st_size, source.st_mtime_ns):
        raise ValueError(f"Original changed after the plan was prepared: {path}")
    sha256 = item.get("source_sha256") or digest(path)
    if not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError("Expected a source SHA-256")
    chunk_id = item["chunk_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", chunk_id):
        raise ValueError(f"Unsafe chunk identifier: {chunk_id}")
    start, end = (item["timestamps"][key] for key in ("start", "end"))
    point = item["point_sec"] if item["kind"] == "control" else None
    if not (math.isfinite(start) and math.isfinite(end) and 0.0 <= start < end):
        raise ValueError(f"Invalid evidence interval for {chunk_id}")
    if point is not None and not start <= point < end:
        raise ValueError(f"Control point is outside the evidence interval for {chunk_id}")
    gap = item.get("excluded_interval")
    index = _original_index(path, sha256, work)
    all_pts = np.asarray(index["pts"], dtype=np.int64)
    time_base = Fraction(index["time_base"])
    origin = Fraction(index["time_origin_sec"])
    # Integer comparisons use the original time base. Rounding the interval to the
    # adjacent tick gives a stable half-open boundary at exact decimal frame starts.
    first = math.ceil((Fraction(str(start)) + origin) / time_base - Fraction(1, 10**6))
    after = math.ceil((Fraction(str(end)) + origin) / time_base - Fraction(1, 10**6))
    lo, hi = np.searchsorted(all_pts, [first, after])
    pts = all_pts[lo:hi]
    times = pts * float(time_base) - float(origin)
    dense = item.get("dense_review_seconds")
    sample_times = item.get("review_sample_times")
    offsets, point_index = _select_frames(times, n, point, gap, dense, sample_times)
    selected_pts = [int(pts[i]) for i in offsets]
    proof = {
        "chunk_id": chunk_id,
        "video_id": item["video_id"],
        "source_sha256": sha256,
        "interval_seconds": {"start": start, "end": end},
        "requested_frames": n,
        "available_frames": len(pts),
        "actual_frames": len(offsets),
        "frame_shortfall": n - len(offsets),
        "frame_indices": [int(lo) + i for i in offsets],
        "frame_pts": selected_pts,
        "frame_time_base": index["time_base"],
        "time_origin_sec": index["time_origin_sec"],
        "frame_source_sec": [float(times[i]) for i in offsets],
        "index_method": index["method"],
        "decoder": "FFmpeg software decode of original video",
        "is_complete": len(offsets) == n,
    }
    if dense is not None:
        proof["dense_review_seconds"] = dense
    if sample_times is not None:
        proof["review_sample_times"] = sample_times
    if pixels != 512:
        proof["review_pixels"] = pixels
    if point is not None:
        proof["point_sec"] = point
        proof["point_frame_index"] = int(lo) + point_index if point_index is not None else None
        proof["point_frame_position"] = (
            offsets.index(point_index) + 1 if point_index is not None else None
        )
        point_frame = float(times[point_index]) if point_index is not None else None
        proof["point_frame_source_sec"] = point_frame
        proof["point_frame_distance_sec"] = (
            abs(point_frame - point) if point_frame is not None else None
        )
        proof["point_frame_in_exclusion"] = bool(
            point_frame is not None and gap and gap["start"] <= point_frame < gap["end"]
        )
    folder = work / "frames" / chunk_id / str(n)
    receipt = folder / "frames.json"
    files = [folder / f"{i:02d}.jpg" for i in range(1, len(offsets) + 1)]
    if receipt.is_file():
        previous = read(receipt)
        if any(previous.get(key) != value for key, value in proof.items()) or previous.get(
            "sha256"
        ) != [digest(file) for file in files]:
            raise ValueError(f"Stored evidence changed: {folder}")
        return previous, files
    folder.mkdir(parents=True, exist_ok=True)
    if selected_pts:
        with TemporaryDirectory(dir=folder) as directory:
            seek = max(0, min(start, proof["frame_source_sec"][0]) - 0.001)
            results = _extract(
                path, seek, end, selected_pts, index["time_base"], Path(directory), pixels
            )
            for result, file in zip(results, files, strict=True):
                result.replace(file)
    proof["sha256"] = [digest(file) for file in files]
    save(receipt, proof)
    return proof, files
