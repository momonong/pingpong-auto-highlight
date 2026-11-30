"""Extract V3-Rally's audio and optical-flow features from the original recordings."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from pingpong_highlight.pipeline.media import probe_media
from research.tt_highlights_v1.common import digest, read, save
from research.tt_v3_student.corpus import FEATURE_VERSION, V3, load, original

FPS = 6
WIDTH, HEIGHT = 160, 96
AUDIO_RATE = 16000
FFT = 512
HOP = 320
MELS = 20
BINS = 8
SIDE_REGIONS = (np.s_[45:92, 12:150], np.s_[10:55, 12:150])
SIDE_CHANNELS = ("diff", "flow", "flow_x", "flow_y")
MOTION_CHANNELS = tuple(
    f"{side}_{channel}" for side in ("near", "far") for channel in SIDE_CHANNELS
)


def _motion_pair(previous: np.ndarray, frame: np.ndarray) -> np.ndarray:
    diff = cv2.absdiff(frame, previous)
    flow = cv2.calcOpticalFlowFarneback(previous, frame, None, 0.5, 2, 13, 2, 5, 1.1, 0)
    # Remove a global translation, such as a small camera shift.
    flow -= np.median(flow[12:84:8, 12:148:8], axis=(0, 1))
    values = []
    for region in SIDE_REGIONS:
        d = diff[region]
        f = flow[region]
        strength = np.sqrt(np.square(f).sum(axis=-1))
        active = d >= 7
        weight = np.where(active, strength, 0.0)
        total = max(float(weight.sum()), 1e-6)
        values.extend(
            (
                float(np.where(active, d, 0.0).mean()),
                float(np.where(active, strength, 0.0).mean()),
                float((weight * f[:, :, 0]).sum()) / total,
                float((weight * f[:, :, 1]).sum()) / total,
            )
        )
    return np.asarray(values, dtype=np.float32)


def motion(path: Path, rotation: int, limit: float | None = None) -> np.ndarray:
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
        *([] if limit is None else ["-t", str(limit)]),
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    output = []
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as process,
    ):
        assert process.stdout is not None
        previous = None
        while raw := process.stdout.read(WIDTH * HEIGHT):
            if len(raw) != WIDTH * HEIGHT:
                raise ValueError("Incomplete NVDEC grayscale frame")
            frame = cv2.GaussianBlur(np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH), (3, 3), 0)
            output.append(
                np.zeros(len(MOTION_CHANNELS), np.float32)
                if previous is None
                else _motion_pair(previous, frame)
            )
            previous = frame
        if process.wait():
            log.seek(0)
            raise RuntimeError(
                f"NVDEC decode failed: {log.read().decode(errors='replace').strip()}"
            )
    if not output:
        raise ValueError("The motion timeline is empty")
    return np.stack(output)


def _mel_bank() -> np.ndarray:
    frequencies = np.fft.rfftfreq(FFT, 1 / AUDIO_RATE)
    lo, hi = 2595 * np.log10(1 + np.array([80, 7600]) / 700)
    edges = 700 * np.expm1(np.linspace(lo, hi, MELS + 2) / 2595 * np.log(10))
    filters = []
    for low, center, high in zip(edges[:-2], edges[1:-1], edges[2:], strict=True):
        weights = np.maximum(
            0,
            np.minimum(
                (frequencies - low) / (center - low), (high - frequencies) / (high - center)
            ),
        )
        filters.append(weights / weights.sum())
    return np.asarray(filters, dtype=np.float32)


def logmel(path: Path, limit: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-af",
        f"aresample={AUDIO_RATE}:async=1:first_pts=0",
        *([] if limit is None else ["-t", str(limit)]),
        "-f",
        "s16le",
        "pipe:1",
    ]
    reply = subprocess.run(command, capture_output=True, check=True)
    signal = np.frombuffer(reply.stdout, dtype="<i2").astype(np.float32) / 32768.0
    windows = np.lib.stride_tricks.sliding_window_view(signal, FFT)[::HOP]
    taper = np.hanning(FFT).astype(np.float32)
    bank = _mel_bank()
    out = []
    for start in range(0, len(windows), 4096):
        transformed = np.fft.rfft(windows[start : start + 4096] * taper)
        power = np.square(transformed.real) + np.square(transformed.imag)
        out.append(np.log(np.maximum(power.astype(np.float32) @ bank.T, 1e-8)))
    times = (np.arange(len(windows), dtype=np.float64) * HOP + FFT / 2) / AUDIO_RATE
    return times, np.concatenate(out)


def audible_peaks(root: Path, source: dict) -> np.ndarray:
    """Read the same 2-4 kHz detector timeline from its sealed V3 feature hash."""
    proof = source["feature_provenance"]
    if proof["origin"] == "verified_v1_cache":
        paths = [
            marker.parent / "features.npz"
            for marker in (root / "data/experiments/tt-highlights-v1/media").glob("*/source.json")
            if read(marker).get("proxy_sha256") == proof["proxy_sha256"]
        ]
    else:
        paths = [root / V3 / "feature_cache" / source["sha256"] / "features.npz"]
    if len(paths) != 1 or digest(paths[0]) != proof["features_sha256"]:
        raise ValueError("The original transient timeline is unavailable or differs from V3")
    with np.load(paths[0], allow_pickle=False) as source_data:
        peaks = source_data["hits"].astype(np.float64)
    if np.any(np.diff(peaks) < 0) or not np.isfinite(peaks).all():
        raise ValueError("Invalid transient time sequence")
    return peaks


def scan_source(root: Path, destination: Path, source: dict, limit: float | None = None) -> dict:
    ident = source["video_id"]
    data_file, receipt_file = (destination / f"{ident}{ext}" for ext in (".npz", ".json"))
    if limit is None and receipt_file.exists():
        given = read(receipt_file)
        if (
            given["version"] != FEATURE_VERSION
            or given["source_sha256"] != source["sha256"]
            or digest(data_file) != given["data_sha256"]
        ):
            raise ValueError(f"Feature receipt differs from the stored array: {ident}")
        original(source)
        return given
    path = original(source, verify_bytes=limit is None)
    media = probe_media(path)
    peaks = audible_peaks(root, source)
    begin = time.perf_counter()
    images = motion(path, media.rotation, limit)
    seconds_motion = time.perf_counter() - begin
    begin = time.perf_counter()
    if media.has_audio:
        audio_t, audio = logmel(path, limit)
    else:
        audio_t, audio = np.empty(0), np.empty((0, MELS), dtype=np.float32)
    seconds_audio = time.perf_counter() - begin
    original(source)
    duration = min(media.duration, limit) if limit else media.duration
    if (
        abs(len(images) / FPS - duration) >= 0.45
        or not np.isfinite(images).all()
        or not np.isfinite(audio).all()
        or (media.has_audio and abs(audio_t[-1] - duration) >= 1.0)
    ):
        raise ValueError(f"Feature timelines do not cover the original interval: {ident}")
    result = {
        "version": FEATURE_VERSION,
        "source_sha256": source["sha256"],
        "video_id": ident,
        "media_seconds": duration,
        "motion_samples": len(images),
        "logmel_samples": len(audio_t),
        "transients": int((peaks < duration).sum()),
        "has_audio": media.has_audio,
        "decode_device": "CUDA/NVDEC",
        "flow": "OpenCV Farneback",
        "opencv": cv2.__version__,
        "motion_seconds": round(seconds_motion, 4),
        "audio_seconds": round(seconds_audio, 4),
    }
    if limit is None:
        with tempfile.NamedTemporaryFile(dir=destination, suffix=".npz", delete=False) as stream:
            np.savez_compressed(stream, motion=images, audio_t=audio_t, logmel=audio, hits=peaks)
            temp = Path(stream.name)
        os.replace(temp, data_file)
        result["data_sha256"] = digest(data_file)
        save(receipt_file, result)
    return result


def cadence(hits: np.ndarray) -> tuple[float, float, int]:
    gaps = np.diff(hits)
    valid = (gaps >= 0.16) & (gaps <= 1.25)
    longest = current = int(len(hits) > 0)
    for accepted in valid:
        current = current + 1 if accepted else 1
        longest = max(longest, current)
    return (
        float(np.mean(gaps[valid])) if valid.any() else 0.0,
        float(np.var(gaps[valid])) if valid.any() else 0.0,
        longest,
    )


def _aggregate(times: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(times, edges)
    result = []
    for left, right in pairwise(indices):
        result.append(
            values[left:right].mean(axis=0) if right > left else np.zeros(values.shape[1])
        )
    return np.asarray(result, dtype=np.float32)


def window(
    item: dict,
    motion_values: np.ndarray,
    logmel_t: np.ndarray,
    logmel_values: np.ndarray,
    hits: np.ndarray,
) -> tuple[np.ndarray, dict]:
    start, end = item["timestamps"]["start"], item["timestamps"]["end"]
    edges = np.linspace(start, end, BINS + 1)
    motion_t = np.arange(len(motion_values)) / FPS
    a, b = np.searchsorted(motion_t, [start, end])
    segment = motion_values[a:b]
    if len(segment) < BINS:
        raise ValueError("Too few original optical-flow samples for the frozen window")
    p, q = np.searchsorted(hits, [start, end])
    nearby = hits[p:q]
    cadence_mean, cadence_var, longest = cadence(nearby)
    near, far = np.maximum(segment[:, 1], 0), np.maximum(segment[:, 5], 0)
    bilateral = float(np.quantile(np.sqrt(near * far), 0.85))
    dynamic = float(np.quantile(segment[:, 0] + segment[:, 4], 0.85))
    audio_curve = np.diff(np.searchsorted(nearby, edges)) / np.diff(edges)
    curve = _aggregate(motion_t, motion_values, edges)
    mel = _aggregate(logmel_t, logmel_values, edges)
    descriptor = item["features_vector"]
    tail = [
        len(nearby) / (end - start),
        cadence_mean,
        cadence_var,
        longest,
        bilateral,
        dynamic,
        descriptor["local_score"],
        descriptor["sustained_bilateral_peak_sec"],
        float(len(logmel_t) > 0),
    ]
    local = {
        "peak_count": len(nearby),
        "peak_streak": longest,
        "bilateral_flow_p85": bilateral,
        "motion_energy_p85": dynamic,
        "cadence_gap_variance_sec2": cadence_var,
        "abrupt_end": float(np.mean(curve[:4, [0, 4]]) - np.mean(curve[-2:, [0, 4]])),
    }
    return np.concatenate(
        [curve.ravel(), np.abs(curve[:, [2, 3, 6, 7]]).ravel(), mel.ravel(), audio_curve, tail],
        dtype=np.float32,
    ), local


def combine(corpus: dict, work: Path) -> dict:
    directory = work / FEATURE_VERSION
    xs, ids, locals_ = [], [], {}
    for vid in sorted(corpus["sources"]):
        with np.load(directory / (vid + ".npz"), allow_pickle=False) as data:
            items = [row for row in corpus["items"].values() if row["video_id"] == vid]
            motion_values, audio_t, mel, peaks = (
                data["motion"],
                data["audio_t"],
                data["logmel"],
                data["hits"],
            )
            # The sound floor of each recording is an input-only normalizer.
            if len(mel):
                mel = mel - np.median(mel, axis=0)
            for row in sorted(items, key=lambda r: r["chunk_id"]):
                x, local = window(row, motion_values, audio_t, mel, peaks)
                ids.append(row["chunk_id"])
                xs.append(x)
                locals_[row["chunk_id"]] = local
    data = work / "window_features.npz"
    with tempfile.NamedTemporaryFile(dir=work, suffix=".npz", delete=False) as stream:
        np.savez_compressed(stream, ids=ids, x=np.stack(xs))
        temp = Path(stream.name)
    os.replace(temp, data)
    save(work / "window_metadata.json", locals_)
    receipt = {
        "version": FEATURE_VERSION,
        "cohort_sha256": corpus["archive_sha256"],
        "rows": len(xs),
        "features": len(xs[0]),
        "data_sha256": digest(data),
        "metadata_sha256": digest(work / "window_metadata.json"),
        "source_receipts": {
            vid: digest(directory / f"{vid}.json") for vid in sorted(corpus["sources"])
        },
    }
    save(work / "features_complete.json", receipt)
    return receipt


def matrices(corpus: dict, work: Path) -> tuple[dict[str, np.ndarray], dict]:
    path = work / "window_features.npz"
    meta = work / "window_metadata.json"
    evidence = read(work / "features_complete.json")
    if (
        evidence["cohort_sha256"] != corpus["archive_sha256"]
        or evidence["version"] != FEATURE_VERSION
        or evidence["data_sha256"] != digest(path)
        or evidence["metadata_sha256"] != digest(meta)
    ):
        raise ValueError("Window matrices differ from their validated receipt")
    with np.load(path, allow_pickle=False) as data:
        result = dict(zip(data["ids"], data["x"], strict=True))
    metadata = read(meta)
    if result.keys() != metadata.keys() or result.keys() != corpus["items"].keys():
        raise ValueError("Window matrix does not cover the original cohort")
    return result, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    os.umask(0o077)
    cv2.setNumThreads(1)
    root, work = args.root.resolve(), args.work.resolve()
    corpus = load(root)
    out = work / FEATURE_VERSION
    out.mkdir(parents=True, exist_ok=True)
    sources = list(corpus["sources"].values())
    if args.smoke:
        print(json.dumps(scan_source(root, out, sources[0], limit=12)), flush=True)
        return

    def scan(source):
        result = scan_source(root, out, source)
        print(json.dumps(result), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(scan, sources))
    print(json.dumps(combine(corpus, work)), flush=True)


if __name__ == "__main__":
    main()
