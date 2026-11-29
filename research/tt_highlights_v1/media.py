"""Audio peaks, two-sided OpenCV motion, distinct windows, and real image evidence."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import cv2
import numpy as np

from pingpong_highlight.pipeline.audio import analyze_audio
from pingpong_highlight.pipeline.media import probe_media
from pingpong_highlight.pipeline.normalize import contextual_robust_z

from .common import FPS, OLD, PINNED, STAGING, WORK, dataset_id, digest, ffmpeg, read, save

MEDIA = WORK / "media"
MANIFEST = WORK / "chunks.json"
AUDIT = WORK / "idle_sample.json"
cv2.setNumThreads(1)


def audio_peaks(video, folder, src):
    for receipt in sorted((OLD / "local").glob("*/prepared.json")):
        prior = read(receipt)
        cache = receipt.parent / "local_features.npz"
        if (
            prior["source"]["name"] == video + ".mp4"
            and prior["source"]["md5"] == src["original_md5"]
            and cache.is_file()
        ):
            with np.load(cache, allow_pickle=False) as data:
                return data[
                    "impacts_sec"
                ].copy(), "verified original, existing FFmpeg 2-4 kHz peaks"
    from pathlib import Path

    original = Path(src["original_path"])
    band = folder / "2-4khz.wav"
    ffmpeg(
        [
            "-i",
            original,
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
    audio = analyze_audio(band, probe_media(original))
    return np.array([e.time for e in audio.events]), "FFmpeg 2-4 kHz peaks"


def side_energy(diff):
    tiles = cv2.resize(diff, (8, 4), interpolation=cv2.INTER_AREA).ravel().astype(float)
    return max(0.0, float(np.partition(tiles, -5)[-5:].mean() - 0.55 * np.median(tiles)))


def features(video):
    folder = MEDIA / video
    meta = read(folder / "source.json")
    target, note = folder / "features.npz", folder / "features.json"
    if target.exists() and note.exists():
        prior = read(note)
        if prior["proxy_sha256"] == meta["proxy_sha256"]:
            if digest(target) != prior["sha256"]:
                raise ValueError(f"Stored temporal features changed for {video}")
            return
    impacts, audio_method = audio_peaks(video, folder, meta)
    stream = cv2.VideoCapture(str(folder / "review_proxy.mp4"))
    if not stream.isOpened() or abs(stream.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
        raise RuntimeError("OpenCV could not decode the verified CFR proxy")
    # Remove the letterbox before measuring play on the near and far halves of the scene.
    scale = min(512 / meta["source_width"], 512 / meta["source_height"])
    w, h = round(meta["source_width"] * scale), round(meta["source_height"] * scale)
    x, y = (512 - w) // 2, (512 - h) // 2
    previous = None
    near, far = [], []
    idx = 0
    try:
        while stream.grab():
            idx += 1
            if idx % 2 == 0:
                continue
            ok, frame = stream.retrieve()
            if not ok:
                raise RuntimeError("OpenCV lost an indexed frame")
            small = cv2.resize(frame[y : y + h, x : x + w], (160, 96), interpolation=cv2.INTER_AREA)
            gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            if previous is None:
                near.append(0.0)
                far.append(0.0)
            else:
                diff = cv2.absdiff(gray, previous)
                diff[diff < 6] = 0
                near.append(side_energy(diff[45:92, 12:150]))
                far.append(side_energy(diff[10:55, 12:150]))
            previous = gray
    finally:
        stream.release()
    if abs(idx / FPS - meta["proxy_duration"]) > 0.2 or not len(impacts):
        raise ValueError("Motion or audio coverage is incomplete")
    t = np.arange(len(near), dtype=float) * 2 / FPS
    near_z = contextual_robust_z(np.asarray(near), t)
    far_z = contextual_robust_z(np.asarray(far), t)
    tmp = folder / "features.working.npz"
    np.savez_compressed(tmp, hits=impacts, t=t, near=near_z, far=far_z)
    tmp.replace(target)
    save(
        note,
        {
            "video_id": video,
            "proxy_sha256": meta["proxy_sha256"],
            "opencv": cv2.__version__,
            "audio_method": audio_method,
            "audio_peaks": len(impacts),
            "motion_samples": len(t),
            "motion_hz": FPS / 2,
            "sha256": digest(target),
        },
    )


def percentile_rank(values):
    ordered = np.sort(values)
    return (
        np.searchsorted(ordered, values, side="left")
        + np.searchsorted(ordered, values, side="right")
    ) / (2 * len(values))


def proposals(video):
    info = read(MEDIA / video / "source.json")
    length = math.floor(min(info["duration"], info["proxy_duration"]) * FPS)
    with np.load(MEDIA / video / "features.npz") as data:
        t, hits = data["t"], data["hits"]
        near = np.convolve(np.maximum(0, data["near"]), np.ones(9) / 9, mode="same")
        far = np.convolve(np.maximum(0, data["far"]), np.ones(9) / 9, mode="same")
    hit_count = np.searchsorted(hits, t + 1.5) - np.searchsorted(hits, t - 1.5)
    alternating = np.sqrt(percentile_rank(near) * percentile_rank(far))
    energy = (
        0.44 * percentile_rank(hit_count) + 0.40 * alternating + 0.16 * percentile_rank(near + far)
    )
    supported = (hit_count >= 2) | (alternating >= 0.62)
    order = np.argsort(-energy, kind="stable")
    chosen = []
    used = np.zeros(length, dtype=bool)
    desired = int(np.clip(round(info["duration"] / 17), 80, 120))
    for j in order:
        centre = round(t[j] * FPS)
        start, end = centre - 30, centre + 30
        if not supported[j] or start < 0 or end > length or np.any(used[start:end]):
            continue
        used[start:end] = True
        chosen.append(
            {
                "video_id": video,
                "start_frame": start,
                "end_frame": end,
                "anchor": centre,
                "local_score": round(float(energy[j]), 6),
            }
        )
        if len(chosen) == desired:
            break
    if len(chosen) != desired:
        raise ValueError(
            f"{video} produced {len(chosen)} disjoint candidate cores, target {desired}"
        )
    chosen.sort(key=lambda c: c["start_frame"])
    return chosen, length, t, energy, hits


def extend_windows(by_video, duration_frames):
    # All cores are distinct, not multiple views of the same instant. Spend the remaining
    # timeline allowance on sustained action at their edges instead of padding every clip.
    slots = []
    base = 0
    for video, (chunks, length, t, energy, hits) in by_video.items():
        base += sum(c["end_frame"] - c["start_frame"] for c in chunks)
        for i, c in enumerate(chunks):
            left = 0 if i == 0 else (chunks[i - 1]["end_frame"] + c["start_frame"]) // 2
            right = (
                length
                if i + 1 == len(chunks)
                else (c["end_frame"] + chunks[i + 1]["start_frame"]) // 2
            )
            for side, frames in (
                ("left", min(c["start_frame"] - left, 60)),
                ("right", min(right - c["end_frame"], 60)),
            ):
                prev_priority = 2.0
                for d in range(1, frames + 1):
                    frame = c["start_frame"] - d if side == "left" else c["end_frame"] + d - 1
                    sec = frame / FPS
                    m = float(np.interp(sec, t, energy))
                    close = np.searchsorted(hits, sec + 0.6) > np.searchsorted(hits, sec - 0.6)
                    priority = min(prev_priority, 0.72 * m + 0.28 * float(close)) - 0.0006
                    prev_priority = priority
                    if priority < 0.42:
                        break
                    slots.append((priority, video, i, side, d))
    extra = max(0, int(duration_frames * 0.295) - base)
    for _, video, i, side, _ in sorted(slots, reverse=True)[:extra]:
        chunk = by_video[video][0][i]
        if side == "left":
            chunk["start_frame"] -= 1
        else:
            chunk["end_frame"] += 1


def offsets(chunk, n, hits, alternate=False):
    lo, hi = chunk["start_frame"], chunk["end_frame"]
    result = []
    for i in range(n):
        a, b = lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n
        fraction = (0.28 if i % 2 == 0 else 0.72) if alternate else 0.5
        if i == 0:
            fraction = 0.18
        if i == n - 1:
            fraction = 0.82
        target = a + (b - a) * fraction
        eligible = [p * FPS for p in hits if abs(p * FPS - target) <= (b - a) * 0.28]
        if eligible and not alternate and 0 < i < n - 1:
            target = min(eligible, key=lambda x: abs(x - target))
        result.append(max(math.ceil(a - 1e-8), min(math.ceil(b - 1e-8) - 1, round(target))))
    if len(set(result)) != n:
        raise ValueError("Duplicate sampled frame")
    return result


def temporal(chunk):
    with np.load(MEDIA / chunk["video_id"] / "features.npz") as d:
        a, b = chunk["start_frame"] / FPS, chunk["end_frame"] / FPS
        hits = d["hits"]
        hits = hits[(hits >= a) & (hits < b)]
        t, near, far = d["t"], d["near"], d["far"]
        bins = []
        for lo, hi in pairwise(np.linspace(a, b, 9)):
            sel = (t >= lo) & (t < hi)
            bins.append(
                [
                    int(np.sum((hits >= lo) & (hits < hi))),
                    round(float(near[sel].mean()), 2),
                    round(float(far[sel].mean()), 2),
                ]
            )
    return hits, bins


def image_folder(c, stage):
    if stage in ("sol", "astra"):
        base = STAGING / c["video_id"]
        local = base / c["chunk_id"]
        canonical = base / dataset_id(c["video_id"], c["chunk_id"])
        p = local if local.is_dir() and not canonical.is_dir() else canonical
        return p if stage == "sol" else p / "astra"
    return WORK / "evidence" / stage / c["video_id"] / c["chunk_id"]


def images(c, stage, *, destination=None, include_point=False):
    n = 12 if stage == "astra" or stage.startswith("cut_") else 8
    dest = destination if destination is not None else image_folder(c, stage)
    dest.mkdir(parents=True, exist_ok=True)
    hits, stats = temporal(c)
    selected = offsets(c, n, hits, alternate=stage in ("astra", "spot") or stage.startswith("cut_"))
    if stage == "idle" or include_point:
        # Include the exact probability-sampled moment in addition to surrounding context.
        i = min(range(n), key=lambda j: abs(selected[j] - c["point_frame"]))
        selected[i] = c["point_frame"]
        selected.sort()
    paths = [dest / f"{j:02}.jpg" for j in range(1, n + 1)]
    record = dest / "frames.json"
    if record.exists():
        old = read(record)
        if old["frame_indices"] != selected or any(
            not p.exists() or digest(p) != h for p, h in zip(paths, old["sha256"], strict=True)
        ):
            raise RuntimeError(f"Staged evidence changed: {dest}")
        return old, paths
    start = selected[0]
    expr = "+".join(f"eq(n,{v - start})" for v in selected)
    ffmpeg(
        [
            "-ss",
            f"{start / FPS:.9f}",
            "-threads",
            "1",
            "-i",
            MEDIA / c["video_id"] / "review_proxy.mp4",
            "-map",
            "0:v:0",
            "-an",
            "-filter_threads",
            "1",
            "-vf",
            f"select='{expr}'",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            n,
            "-q:v",
            "3",
            "-threads:v",
            "1",
            dest / "%02d.jpg",
        ]
    )
    sizes = [cv2.imread(str(p)).shape[:2] for p in paths]
    if sizes != [(512, 512)] * n or len(set(selected)) != n:
        raise ValueError("Evidence shape mismatch")
    evidence = {
        "video_id": c["video_id"],
        "chunk_id": c["chunk_id"],
        "dataset_chunk_id": dataset_id(c["video_id"], c["chunk_id"]),
        "frame_indices": selected,
        "frame_source_sec": [round(v / FPS, 4) for v in selected],
        "sha256": [digest(p) for p in paths],
        "transient_sec": [round(float(x), 3) for x in hits],
        "temporal_bins": stats,
    }
    save(record, evidence)
    return evidence, paths


def canonicalize_staging():
    # Move previously staged evidence atomically under the paid worker's exclusive run lock.
    for c in read(MANIFEST):
        parent = STAGING / c["video_id"]
        local = parent / c["chunk_id"]
        canonical = parent / dataset_id(c["video_id"], c["chunk_id"])
        if local.is_dir():
            if canonical.exists():
                raise RuntimeError(f"Two staging folders for {canonical.name}")
            local.rename(canonical)
        for folder in (canonical, canonical / "astra"):
            meta = folder / "frames.json"
            if meta.exists():
                value = read(meta)
                if value.get("dataset_chunk_id") != canonical.name:
                    save(meta, dict(value, dataset_chunk_id=canonical.name))


def idle_sample(windows):
    rng = np.random.default_rng(20261129)
    sample = []
    for video in PINNED:
        src = read(MEDIA / video / "source.json")
        length = math.floor(min(src["duration"], src["proxy_duration"]) * FPS)
        retained = np.zeros(length, dtype=bool)
        for c in windows:
            if c["video_id"] == video:
                retained[c["start_frame"] : c["end_frame"]] = True
        for keep, n in ((True, 16), (False, 24)):
            frame_pool = np.flatnonzero(retained if keep else ~retained)
            for idx, f in enumerate(sorted(rng.choice(frame_pool, size=n, replace=False))):
                start = max(0, min(length - 5 * FPS, int(f) - 30))
                sample.append(
                    {
                        "video_id": video,
                        "chunk_id": f"point_{int(keep)}_{idx:03}",
                        "start_frame": start,
                        "end_frame": start + 5 * FPS,
                        "point_frame": int(f),
                        "kept": keep,
                        "stratum_seconds": len(frame_pool) / FPS,
                        "n_in_stratum": n,
                    }
                )
    return sample


def prepare():
    for video in PINNED:
        features(video)
    by_video = {v: proposals(v) for v in PINNED}
    extend_windows(by_video, sum(x[1] for x in by_video.values()))
    chunks = []
    for windows, length, *_ in by_video.values():
        for i, c in enumerate(windows, 1):
            c["chunk_id"] = f"chunk_{i:03d}"
            if not (
                60 <= c["end_frame"] - c["start_frame"] <= 180
                and 0 <= c["start_frame"] < c["end_frame"] <= length
            ):
                raise ValueError("Candidate outside its allowed range")
        if any(a["end_frame"] > b["start_frame"] for a, b in pairwise(windows)):
            raise ValueError("Overlapping chunks")
        chunks.extend(windows)
    if not 250 <= len(chunks) <= 350:
        raise ValueError("Invalid combined chunk count")
    if MANIFEST.exists() and read(MANIFEST) != chunks:
        raise RuntimeError(
            "Candidate definition changed; preserve the existing paid run before creating another"
        )
    save(MANIFEST, chunks)
    samples = idle_sample(chunks)
    if AUDIT.exists() and read(AUDIT) != samples:
        raise RuntimeError("Blind sample changed")
    save(AUDIT, samples)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for _ in pool.map(lambda c: images(c, "sol"), chunks):
            pass
    print(
        f"Staged {len(chunks)} real candidates and a prespecified time sample of {len(samples)}",
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
