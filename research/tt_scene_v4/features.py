"""Measure player-area motion, acoustic cadence and reset cues on the frozen corpus."""

import argparse
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from pingpong_highlight.pipeline.media import probe_media
from research.tt_highlights_v1.common import digest, read, save
from research.tt_v3_student import corpus as v3
from research.tt_v3_student import features as prior

VERSION = "v4-scene-cadence-foreground-1"
PREVIOUS = Path("data/experiments/tt-v3-student-20261130")
WORK = Path("data/experiments/tt-scene-v4-20261130")
WIDTH, HEIGHT, FPS = 240, 144, prior.FPS
REGIONS = ((68, 138, 20, 225), (14, 80, 20, 225))


def save_arrays(path: Path, **arrays) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def foreground_positions(mask: np.ndarray, last: np.ndarray) -> np.ndarray:
    positions = np.full((2, 3), np.nan, dtype=np.float32)
    for side, (top, bottom, left, right) in enumerate(REGIONS):
        paper = mask[top:bottom, left:right]
        count, _, stats, centers = cv2.connectedComponentsWithStats(paper, connectivity=8)
        choices = []
        for idx in range(1, count):
            _, _, width, height, area = stats[idx]
            if area < (60, 28)[side] or area > (3400, 2000)[side] or height < 5 or width < 4:
                continue
            x, y = centers[idx] + [left, top]
            distance = np.linalg.norm(last[side, :2] - [x, y])
            continuity = 1 if np.isnan(distance) else 1 + 1.5 * np.exp(-distance / 24)
            choices.append((float(area * continuity), x, y, area))
        if choices:
            _, x, y, area = max(choices)
            positions[side] = (x, y, np.sqrt(area))
    return positions


def track(path: Path, rotation: int) -> np.ndarray:
    swapped = rotation in (90, 270)
    w, h = (HEIGHT, WIDTH) if swapped else (WIDTH, HEIGHT)
    turn = {90: ",transpose=cclock", 180: ",hflip,vflip", 270: ",transpose=clock"}
    filters = (
        f"scale_cuda={w}:{h}:format=nv12,hwdownload,format=nv12,"
        f"fps={FPS}:start_time=0{turn.get(rotation, '')},format=gray"
    )
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-noautorotate",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "1",
        "-vf",
        filters,
        "-threads",
        "1",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    background = cv2.createBackgroundSubtractorMOG2(180, 20, False)
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    output = []
    last = np.full((2, 3), np.nan, np.float32)
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as process,
    ):
        assert process.stdout is not None
        while raw := process.stdout.read(WIDTH * HEIGHT):
            if len(raw) != WIDTH * HEIGHT:
                raise ValueError("Incomplete NVDEC scene frame")
            image = np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH)
            mask = background.apply(cv2.GaussianBlur(image, (3, 3), 0))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, large)
            last = foreground_positions(mask, last)
            output.append(last)
        if process.wait():
            log.seek(0)
            raise RuntimeError(log.read().decode(errors="replace").strip())
    if not output:
        raise ValueError("Empty NVDEC scene timeline")
    return np.stack(output)


def scan(root: Path, work: Path, source: dict) -> dict:
    vid = source["video_id"]
    directory = work / "tracks"
    directory.mkdir(exist_ok=True)
    destination, marker = (directory / f"{vid}.{ext}" for ext in ("npz", "json"))
    audio = root / PREVIOUS / v3.FEATURE_VERSION / f"{vid}.npz"
    baseline = read(audio.with_suffix(".json"))
    if baseline["source_sha256"] != source["sha256"] or baseline["data_sha256"] != digest(audio):
        raise ValueError(f"The V3 audio/motion timeline changed: {vid}")
    base = {
        "version": VERSION,
        "video_id": vid,
        "source_sha256": source["sha256"],
        "audio_sha256": baseline["data_sha256"],
        "device": "CUDA/NVDEC",
        "fps": FPS,
        "opencv": cv2.__version__,
    }
    if marker.exists():
        result = read(marker)
        v3.original(source)
        if any(result[k] != value for k, value in base.items()) or result["sha256"] != digest(
            destination
        ):
            raise ValueError(f"Stored V4 track differs: {vid}")
        return result
    path = v3.original(source, verify_bytes=True)
    begin = time.monotonic()
    positions = track(path, probe_media(path).rotation)
    v3.original(source)
    if abs(len(positions) / FPS - source["duration"]) > 0.45:
        raise ValueError(f"Scene track does not cover the source duration: {vid}")
    save_arrays(destination, positions=positions)
    result = dict(
        base,
        sha256=digest(destination),
        sampled_frames=len(positions),
        side_support=np.mean(np.isfinite(positions[:, :, 0]), axis=0).tolist(),
        seconds=round(time.monotonic() - begin, 3),
    )
    save(marker, result)
    return result


def span(values: np.ndarray, start: float, end: float) -> np.ndarray:
    return values[max(0, int(np.ceil(start * FPS))) : max(0, int(np.ceil(end * FPS)))]


def entropy(values: np.ndarray, bins: int) -> float:
    counts = np.bincount(values, minlength=bins)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)) / np.log2(bins))


def displacement(track_values: np.ndarray) -> dict:
    # Observed foreground centroids in the two court areas. The centroid is a
    # player-location proxy and the normalization is by local component scale.
    sides = []
    for side in range(2):
        values = track_values[:, side]
        seen = np.isfinite(values[:, 0])
        reliable = seen[1:] & seen[:-1]
        movement = np.diff(values[:, :2], axis=0)[reliable]
        scale = np.maximum(values[1:, 2][reliable] + values[:-1, 2][reliable], 14) / 2
        distances = np.linalg.norm(movement, axis=1) / scale
        # Discard implausible jumps between foreground subjects.
        distances = distances[distances < 2.5]
        n = len(distances)
        sides.append(
            {
                "observations": n,
                "support": float(seen.mean()) if len(seen) else 0.0,
                "entropy": entropy(np.digitize(distances, [0.09, 0.23, 0.48, 0.88]), 5)
                if n >= 5
                else None,
                "mean_step": float(distances.mean()) if n >= 5 else None,
            }
        )
    valid = [x["entropy"] for x in sides if x["entropy"] is not None]
    return {"entropy": float(np.mean(valid)) if valid else None, "near": sides[0], "far": sides[1]}


def summarize_hit_gaps(peaks: np.ndarray, duration: float) -> dict:
    gaps = np.diff(peaks)
    intervals = gaps[(gaps >= 0.16) & (gaps <= 1.25)]
    _, _, streak = prior.cadence(peaks)
    return {
        "density": len(peaks) / duration,
        "peak_count": len(peaks),
        "valid_intervals": len(intervals),
        "gap_mean_seconds": float(intervals.mean()) if len(intervals) else None,
        "gap_variance_sec2": float(intervals.var()) if len(intervals) >= 2 else None,
        "longest_streak": streak,
        "n_gaps_ge_1_25": int(np.sum(gaps >= 1.25)),
    }


def energy_track(motion: np.ndarray) -> np.ndarray:
    raw = np.sqrt(np.maximum(motion[:, 1], 0) * np.maximum(motion[:, 5], 0))
    return raw / max(float(np.quantile(raw, 0.80)), 1e-4)


def restart_cues(peaks: np.ndarray, energy: np.ndarray, start: float, end: float) -> list[dict]:
    result = []
    for before, entry, after in zip(peaks[:-2], peaks[1:-1], peaks[2:], strict=True):
        if not start <= entry < end or entry - before < 0.75 or not 0.16 <= after - entry <= 1.25:
            continue
        lead = min(entry - before, 6.0)
        pre = span(energy, entry - lead + 0.12, entry - 0.17)
        post = span(energy, entry, min(end + 1.25, entry + 1.4))
        if not len(pre) or not len(post):
            continue
        quiet = float(np.mean(pre < 0.75))
        gain = float(np.mean(post) - np.mean(pre))
        result.append(
            {
                "restart_sec": round(float(entry), 4),
                "quiet_gap_seconds": round(float(lead), 4),
                "quiet_motion_fraction": quiet,
                "bilateral_motion_gain": gain,
            }
        )
    return result


def window(
    item: dict, duration: float, positions: np.ndarray, energy: np.ndarray, peaks: np.ndarray
) -> dict:
    start, end = (item["timestamps"][key] for key in ("start", "end"))
    end = min(duration, end)
    left, right = max(0, start - 10.0), min(duration, end + 10.0)
    a, b, c, d = np.searchsorted(peaks, [left, start, end, right])
    within = summarize_hit_gaps(peaks[b:c], end - start)
    nearby = summarize_hit_gaps(peaks[a:d], right - left)
    inside = displacement(span(positions, start, end))
    around = displacement(span(positions, left, right))
    context = span(energy, left, right)
    cues = restart_cues(peaks[a:d], energy, max(left, start - 1.25), end)
    plausible = [r for r in cues if r["quiet_motion_fraction"] >= 0.5]
    seek = max(plausible, key=lambda r: r["quiet_gap_seconds"], default=None)
    return {
        "rhythm": within,
        "context_rhythm": nearby,
        "movement": inside,
        "context_movement": around,
        "context_energy_p25": float(np.quantile(context, 0.25)),
        "context_energy_p75": float(np.quantile(context, 0.75)),
        "context_quiet_fraction": float(np.mean(context < 0.75)),
        "pre_serve_pause_proxy": seek,
        "restart_cues": len(cues),
    }


def vector(row: dict) -> np.ndarray:
    values = []
    for key in ("rhythm", "context_rhythm"):
        signal = row[key]
        values.extend(
            [
                signal["density"],
                signal["gap_mean_seconds"],
                signal["gap_variance_sec2"],
                signal["longest_streak"],
                signal["n_gaps_ge_1_25"],
            ]
        )
    for key in ("movement", "context_movement"):
        for side in ("near", "far"):
            track = row[key][side]
            values.extend([track["entropy"], track["mean_step"], track["support"]])
    pause = row["pre_serve_pause_proxy"] or {}
    values.extend(
        [
            pause.get("quiet_gap_seconds"),
            pause.get("bilateral_motion_gain"),
            row["restart_cues"],
            row["context_quiet_fraction"],
            row["context_energy_p25"],
            row["context_energy_p75"],
        ]
    )
    return np.asarray([x if x is not None else -1.0 for x in values], dtype=np.float32)


def load(work: Path, cohort: dict) -> dict:
    receipt = read(work / "features_receipt.json")
    stored = work / "features.json"
    if (
        receipt["version"] != VERSION
        or receipt["cohort_sha256"] != cohort["archive_sha256"]
        or receipt["sha256"] != digest(stored)
    ):
        raise ValueError("V4 feature receipt differs from the locked cohort")
    rows = read(stored)
    if rows.keys() != cohort["items"].keys():
        raise ValueError("V4 features do not cover all frozen windows")
    return rows


def prepare(root: Path, work: Path, cohort: dict) -> dict:
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(scan, root, work, s) for s in cohort["sources"].values()]
        for task in tasks:
            row = task.result()
            print(f"track {row['video_id'][:10]} {row['sampled_frames']} frames", flush=True)
    values = {}
    tracks = work / "tracks"
    for vid, src in cohort["sources"].items():
        with (
            np.load(
                root / PREVIOUS / v3.FEATURE_VERSION / f"{vid}.npz", allow_pickle=False
            ) as v3_data,
            np.load(tracks / f"{vid}.npz", allow_pickle=False) as v4_data,
        ):
            energies, peaks = energy_track(v3_data["motion"]), v3_data["hits"]
            locations = v4_data["positions"]
            for chunk, item in cohort["items"].items():
                if item["video_id"] == vid:
                    values[chunk] = window(item, src["duration"], locations, energies, peaks)
    save(work / "features.json", values)
    result = {
        "version": VERSION,
        "cohort_sha256": cohort["archive_sha256"],
        "sha256": digest(work / "features.json"),
        "windows": len(values),
        "track_receipts": {vid: digest(tracks / f"{vid}.json") for vid in cohort["sources"]},
    }
    save(work / "features_receipt.json", result)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    prepare(root, root / WORK, v3.load(root))


if __name__ == "__main__":
    main()
