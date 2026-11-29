"""Build the source-driven candidate pool and freeze a reproducible sampling plan."""

import hashlib
import math
import subprocess
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pingpong_highlight.pipeline.audio import analyze_audio
from pingpong_highlight.pipeline.media import probe_media
from pingpong_highlight.pipeline.normalize import contextual_robust_z
from research.tt_highlights_v1.common import FPS, digest, ffmpeg, read, save
from research.tt_highlights_v1.media import MEDIA, cv2, percentile_rank, side_energy
from research.tt_highlights_v2.pool import (
    MIN_WINDOW,
    SUSTAINED_SAMPLES,
    Grid,
    classify_centers,
    new_windows,
    sustain,
    validate_video,
)

SEED = 20261129
TARGET_CLUSTERS = 6
PER_CLUSTER = 24
CONTROL_COUNT = 30
CONTROL_SECONDS = 5.0
FEATURE_NAMES = (
    "audio_peaks_per_sec",
    "near_motion_mean_z",
    "far_motion_mean_z",
    "sustained_bilateral_peak_sec",
    "local_score",
)


def _source_identity(source: dict) -> dict:
    path = Path(source["video_path"])
    if not path.is_absolute() or not isinstance(source["video_id"], str) or not source["video_id"]:
        raise ValueError("Each source must have an absolute path and a nonempty content ID")
    before = path.stat()
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            md5.update(block)
            sha256.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Original changed while hashing: {path}")
    actual = {"size": after.st_size, "md5": md5.hexdigest(), "sha256": sha256.hexdigest()}
    for key, value in actual.items():
        if source.get(key) is not None and source[key] != value:
            raise ValueError(f"Original {key} disagrees with the supplied source: {path}")
    return dict(source, **actual, video_path=str(path.resolve()), mtime_ns=after.st_mtime_ns)


def _previous_caches() -> dict:
    indexed = defaultdict(list)
    for path in sorted(MEDIA.glob("*/source.json")):
        info = read(path)
        indexed[(info["original_bytes"], info["original_md5"])].append((path.parent, info))
    return indexed


def _cached_features(folder: Path, info: dict) -> tuple[dict, tuple[np.ndarray, ...]]:
    path = folder / "features.npz"
    receipt = read(folder / "features.json")
    proxy = folder / "review_proxy.mp4"
    if (
        info["proxy_fps"] != FPS
        or receipt["proxy_sha256"] != info["proxy_sha256"]
        or digest(proxy) != info["proxy_sha256"]
        or digest(path) != receipt["sha256"]
    ):
        raise ValueError(f"Stored proxy or temporal feature checksum mismatch: {folder}")
    with np.load(path, allow_pickle=False) as data:
        series = tuple(data[name] for name in ("t", "hits", "near", "far"))
    if len(series[0]) != receipt["motion_samples"] or len(series[1]) != receipt["audio_peaks"]:
        raise ValueError(f"Stored temporal feature count mismatch: {folder}")
    details = {
        "duration": info["duration"],
        "proxy_duration": info["proxy_duration"],
        "origin": "verified_v1_cache",
        "decoder": info["decoder"],
        "proxy_sha256": info["proxy_sha256"],
        "features_sha256": receipt["sha256"],
        "opencv": receipt["opencv"],
        "audio_method": receipt["audio_method"],
    }
    return details, series


def _nvdec_features(source: dict, work: Path) -> tuple[dict, tuple[np.ndarray, ...]]:
    folder = work / "feature_cache" / source["sha256"]
    folder.mkdir(parents=True, exist_ok=True)
    target, receipt = folder / "features.npz", folder / "features.json"
    if receipt.is_file():
        details = read(receipt)
        if (
            details["source_sha256"] != source["sha256"]
            or digest(target) != details["features_sha256"]
        ):
            raise ValueError(f"Stored temporal features changed: {folder}")
        with np.load(target, allow_pickle=False) as data:
            return details, tuple(data[name] for name in ("t", "hits", "near", "far"))

    path = Path(source["video_path"])
    media = probe_media(path)
    # Requiring CUDA output and downloading that hardware frame blocks software fallback.
    # Normalize the display orientation manually after hardware scaling to 160x96.
    rotation = {90: "transpose=cclock", 180: "hflip,vflip", 270: "transpose=clock"}
    turned = media.rotation in (90, 270)
    width, height = (96, 160) if turned else (160, 96)
    filters = (
        f"scale_cuda={width}:{height}:format=nv12,hwdownload,format=nv12,"
        f"fps={FPS}:start_time=0,select='not(mod(n,2))'"
    )
    if media.rotation in rotation:
        filters += "," + rotation[media.rotation]
    filters += ",format=gray"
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
        "2",
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with TemporaryDirectory(dir=folder) as temp:
        temp = Path(temp)
        near, far, previous = [], [], None
        with (
            (temp / "ffmpeg.log").open("w+b") as log,
            subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as process,
        ):
            assert process.stdout is not None
            frame_bytes = 160 * 96
            while raw := process.stdout.read(frame_bytes):
                if len(raw) != frame_bytes:
                    raise RuntimeError(f"Truncated NVDEC frame: {path}")
                gray = cv2.GaussianBlur(np.frombuffer(raw, np.uint8).reshape(96, 160), (3, 3), 0)
                if previous is None:
                    near.append(0.0)
                    far.append(0.0)
                else:
                    delta = cv2.absdiff(gray, previous)
                    delta[delta < 6] = 0
                    near.append(side_energy(delta[45:92, 12:150]))
                    far.append(side_energy(delta[10:55, 12:150]))
                previous = gray
            if process.wait() != 0:
                log.seek(0)
                reason = log.read().decode(errors="replace").strip()
                raise RuntimeError(f"CUDA/NVDEC motion extraction failed for {path}: {reason}")
        times = np.arange(len(near), dtype=float) * 2 / FPS
        if not len(times) or abs(len(times) * 2 / FPS - media.duration) > 0.3:
            raise ValueError(f"NVDEC motion timeline does not cover the complete video: {path}")
        hits = np.array([], dtype=float)
        audio_method = "No audio stream"
        if media.has_audio:
            band = temp / "2-4khz.wav"
            ffmpeg(
                [
                    "-threads",
                    "2",
                    "-i",
                    path,
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-af",
                    "aresample=16000:async=1:first_pts=0,highpass=f=2000,lowpass=f=4000",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    band,
                ]
            )
            hits = np.array([event.time for event in analyze_audio(band, media).events])
            audio_method = "FFmpeg 2-4 kHz peaks"
        near = contextual_robust_z(np.array(near), times)
        far = contextual_robust_z(np.array(far), times)
        temporary = temp / "features.npz"
        np.savez_compressed(temporary, t=times, hits=hits, near=near, far=far)
        temporary.replace(target)
    details = {
        "duration": media.duration,
        "proxy_duration": min(media.duration, len(times) * 2 / FPS),
        "origin": "new_nvdec",
        "source_sha256": source["sha256"],
        "decoder": "FFmpeg CUDA/NVDEC (forced CUDA frame output and hwdownload)",
        "features_sha256": digest(target),
        "opencv": cv2.__version__,
        "audio_method": audio_method,
    }
    save(receipt, details)
    return details, (times, hits, near, far)


def _make_grid(series: tuple[np.ndarray, ...], info: dict) -> Grid:
    times, hits, near, far = series
    frames = np.arange(len(times)) * 2
    if (
        not len(times)
        or near.shape != times.shape
        or far.shape != times.shape
        or not all(np.all(np.isfinite(values)) for values in series)
        or np.any(np.diff(hits) < 0)
        or not np.allclose(times * FPS, frames, atol=1e-9, rtol=0)
    ):
        raise ValueError("Invalid temporal features")
    length = min(round(info["proxy_duration"] * FPS), math.floor(info["duration"] * FPS))
    keep = frames < length
    frames, times, near, far = frames[keep], times[keep], near[keep], far[keep]
    if not len(frames) or not 0 < length - frames[-1] <= 2:
        raise ValueError("Temporal features do not cover the duration")
    width = min(SUSTAINED_SAMPLES, len(frames))
    kernel = np.ones(width) / width
    smooth_near = np.convolve(np.maximum(0, near), kernel, mode="same")
    smooth_far = np.convolve(np.maximum(0, far), kernel, mode="same")
    hit_count = np.searchsorted(hits, times + 1.5) - np.searchsorted(hits, times - 1.5)
    audio_rank = percentile_rank(hit_count)
    near_rank, far_rank = percentile_rank(smooth_near), percentile_rank(smooth_far)
    bilateral = np.sqrt(near_rank * far_rank)
    motion_rank = percentile_rank(smooth_near + smooth_far)
    score = 0.44 * audio_rank + 0.40 * bilateral + 0.16 * motion_rank
    thresholds = max(0.0, float(np.median(near))), max(0.0, float(np.median(far)))
    run = sustain((near > thresholds[0]) & (far > thresholds[1]))
    tier = classify_centers(score, hit_count, run >= SUSTAINED_SAMPLES)
    return Grid(
        frames,
        length,
        hits,
        hit_count,
        audio_rank,
        near,
        far,
        near_rank,
        far_rank,
        bilateral,
        motion_rank,
        thresholds,
        run,
        score,
        tier,
    )


def _vector(grid: Grid, start: float, end: float, anchor: float) -> dict:
    times = grid.frames / FPS
    lo, hi = np.searchsorted(times, [start, end])
    hit_lo, hit_hi = np.searchsorted(grid.hits, [start, end])
    near = grid.near[lo:hi]
    far = grid.far[lo:hi]
    peaks = sustain((near > grid.side_thresholds[0]) & (far > grid.side_thresholds[1]))
    values = (
        (hit_hi - hit_lo) / (end - start),
        float(near.mean()) if len(near) else 0.0,
        float(far.mean()) if len(far) else 0.0,
        min(end - start, float(peaks.max(initial=0)) * 2 / FPS),
        float(np.interp(anchor, times, grid.score)),
    )
    return {name: round(float(value), 8) for name, value in zip(FEATURE_NAMES, values, strict=True)}


def _gaps(windows: list[dict], duration: float) -> list[tuple[float, float]]:
    end = 0.0
    gaps = []
    for window in windows:
        a, b = (window["timestamps"][key] for key in ("start", "end"))
        if a > end:
            gaps.append((end, a))
        end = max(end, b)
    if end < duration:
        gaps.append((end, duration))
    return gaps


def _kmeans(values: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = len(values)
    best = None
    for _ in range(16):
        centers = [values[rng.integers(n)]]
        nearest = np.full(n, np.inf)
        for _ in range(1, k):
            nearest = np.minimum(nearest, ((values - centers[-1]) ** 2).sum(axis=1))
            centers.append(values[rng.choice(n, p=nearest / nearest.sum())])
        centers = np.array(centers)
        for _ in range(200):
            distances = ((values[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = distances.argmin(axis=1)
            if len(np.unique(labels)) != k:
                break
            updated = np.stack([values[labels == i].mean(axis=0) for i in range(k)])
            if np.allclose(centers, updated, rtol=0.0, atol=1e-10):
                error = float(distances[np.arange(n), labels].sum())
                if best is None or error < best[0]:
                    best = error, labels, updated
                break
            centers = updated
    if best is None:
        raise RuntimeError("K-means could not fit nonempty clusters")
    return best[1], best[2]


def _assign_clusters(rows: list[dict], model_rng, sample_rng) -> tuple[list[dict], dict]:
    if not rows:
        return [], {"target_clusters": TARGET_CLUSTERS, "observed_clusters": 0}
    values = np.asarray([[row["features_vector"][name] for name in FEATURE_NAMES] for row in rows])
    average = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0] = 1.0
    normalized = (values - average) / scale
    k = min(TARGET_CLUSTERS, len(np.unique(normalized, axis=0)))
    labels, centers = _kmeans(normalized, k, model_rng)
    clusters = []
    order = sorted(range(k), key=lambda i: (centers[i, -1], *centers[i]))
    names = ["聲峰密度", "近側平均運動", "遠側平均運動", "雙側持續峰", "本地分數"]
    for ordinal, index in enumerate(order, 1):
        cluster_id = f"cluster_{ordinal:02d}"
        members = np.flatnonzero(labels == index)
        selected_count = min(PER_CLUSTER, len(members))
        chosen = set(sample_rng.choice(members, size=selected_count, replace=False))
        peak = int(np.abs(centers[index]).argmax())
        direction = "偏高" if centers[index, peak] >= 0 else "偏低"
        for i in members:
            rows[i].update(cluster_id=cluster_id, selected=i in chosen)
        clusters.append(
            {
                "cluster_id": cluster_id,
                "name": f"{ordinal:02d} {names[peak]}{direction}",
                "count": len(members),
                "selected_count": selected_count,
                "shortfall_to_20": max(0, 20 - len(members)),
                "cluster_sampling_rate": float(selected_count / len(members)),
                "centroid_vector": dict(
                    zip(FEATURE_NAMES, values[members].mean(axis=0).tolist(), strict=True)
                ),
            }
        )
    return clusters, {
        "method": "standardized Euclidean k-means++ with 16 deterministic restarts",
        "target_clusters": TARGET_CLUSTERS,
        "observed_clusters": len(clusters),
        "feature_order": list(FEATURE_NAMES),
        "feature_mean": average.tolist(),
        "feature_scale": scale.tolist(),
        "candidate_sample_method": "simple random sampling without replacement within each cluster",
        "target_per_cluster": PER_CLUSTER,
    }


def prepare_plan(sources: list[dict], work: Path) -> dict:
    """Create candidate windows, feature clusters, and uniform excluded-time controls."""
    if not sources:
        raise ValueError("The source list is empty")
    work = Path(work)
    cache = _previous_caches()
    source_rows, candidates, gaps, grids = [], [], [], {}
    seen_ids, seen_contents = set(), set()
    for requested in sorted(sources, key=lambda row: row["video_id"]):
        source = _source_identity(requested)
        video_id, sha256 = source["video_id"], source["sha256"]
        if video_id in seen_ids or sha256 in seen_contents:
            raise ValueError(f"Duplicate source identity or content: {video_id}")
        seen_ids.add(video_id)
        seen_contents.add(sha256)
        reuse = cache.get((source["size"], source["md5"]), [])
        if reuse:
            info, series = _cached_features(*reuse[0])
        else:
            info, series = _nvdec_features(source, work)
        duration = info["duration"]
        grid = grids[video_id] = _make_grid(series, info)
        windows = []
        if grid.length >= MIN_WINDOW:
            v2 = new_windows(video_id, grid.length, grid.frames, grid.tier, grid.score, [])
            validate_video(video_id, grid, v2)
            v2.sort(key=lambda row: (row["start_frame"], row["end_frame"]))
            for i, window in enumerate(v2, 1):
                start, end, anchor = (
                    window[key] / FPS for key in ("start_frame", "end_frame", "anchor")
                )
                windows.append(
                    {
                        "video_id": video_id,
                        "video_path": source["video_path"],
                        "source_size": source["size"],
                        "source_mtime_ns": source["mtime_ns"],
                        "source_sha256": sha256,
                        "chunk_id": f"{sha256}_c{i:04d}",
                        "kind": "candidate",
                        "timestamps": {"start": start, "end": end},
                        "anchor_sec": anchor,
                        "features_vector": _vector(grid, start, end, anchor),
                    }
                )
        exclusions = _gaps(windows, duration)
        candidates.extend(windows)
        gaps.extend((source, duration, start, end) for start, end in exclusions)
        uncovered = math.fsum(b - a for a, b in exclusions)
        source_rows.append(
            dict(
                source,
                duration=duration,
                candidate_count=len(windows),
                candidate_coverage_seconds=duration - uncovered,
                excluded_seconds=uncovered,
                feature_provenance=info,
            )
        )

    model_rng, sample_rng, control_rng = [
        np.random.default_rng(x) for x in np.random.SeedSequence(SEED).spawn(3)
    ]
    clusters, method = _assign_clusters(candidates, model_rng, sample_rng)
    controls = []
    if gaps:
        cumulative = np.array(list(accumulate(end - start for _, _, start, end in gaps)))
        for i, offset in enumerate(control_rng.uniform(0.0, cumulative[-1], CONTROL_COUNT), 1):
            gap_index = int(np.searchsorted(cumulative, offset, side="right"))
            source, duration, left, right = gaps[gap_index]
            point = min(
                float(left + offset - (cumulative[gap_index - 1] if gap_index else 0.0)),
                math.nextafter(right, left),
            )
            width = min(CONTROL_SECONDS, duration)
            fully_excluded = right - left >= width
            window_left, window_right = (left, right) if fully_excluded else (0.0, duration)
            start = max(window_left, min(point - width / 2, window_right - width))
            end = min(window_right, start + width)
            video_id, sha256 = source["video_id"], source["sha256"]
            controls.append(
                {
                    "video_id": video_id,
                    "video_path": source["video_path"],
                    "source_size": source["size"],
                    "source_mtime_ns": source["mtime_ns"],
                    "source_sha256": sha256,
                    "chunk_id": f"{sha256}_b{i:03d}",
                    "cluster_id": "control",
                    "kind": "control",
                    "selected": True,
                    "timestamps": {"start": start, "end": end},
                    "point_sec": point,
                    "excluded_interval": {"start": left, "end": right},
                    "window_inside_exclusion": fully_excluded,
                    "label_scope": "central_point_only",
                    "features_vector": _vector(grids[video_id], start, end, point),
                }
            )
    return {
        "sources": source_rows,
        "clusters": clusters,
        "items": candidates + controls,
        "seed": SEED,
        "sampling": {
            **method,
            "control_sample_method": (
                "independent uniform points over all excluded intervals, weighted by duration"
            ),
            "target_controls": CONTROL_COUNT,
            "actual_controls": len(controls),
            "control_window_seconds": CONTROL_SECONDS,
            "controls_with_fully_excluded_window": sum(
                row["window_inside_exclusion"] for row in controls
            ),
        },
        "coverage": {
            "source_seconds": math.fsum(row["duration"] for row in source_rows),
            "candidate_seconds": math.fsum(
                row["candidate_coverage_seconds"] for row in source_rows
            ),
            "excluded_seconds": math.fsum(row["excluded_seconds"] for row in source_rows),
            "excluded_intervals": len(gaps),
        },
    }
