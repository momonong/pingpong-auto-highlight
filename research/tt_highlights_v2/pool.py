"""Build the v2 candidate manifest from the three pinned v1 feature timelines."""

import csv
import math
import os
import subprocess
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from research.tt_highlights_v1.common import FPS, OLD, PINNED, ROOT, WORK, digest, read, save
from research.tt_highlights_v1.media import MEDIA, percentile_rank

OUTPUT = ROOT / "data/experiments/tt-highlights-v2"
REVIEW = ROOT / "reports/process_review"
MIN_WINDOW = 5 * FPS
MAX_WINDOW = 15 * FPS
CONTEXT = round(1.25 * FPS)
MERGE_GAP = 4 * FPS
SUSTAINED_SAMPLES = 9


@dataclass
class Grid:
    frames: np.ndarray
    length: int
    hits: np.ndarray
    hit_count: np.ndarray
    audio_rank: np.ndarray
    near: np.ndarray
    far: np.ndarray
    near_rank: np.ndarray
    far_rank: np.ndarray
    bilateral: np.ndarray
    motion_rank: np.ndarray
    side_thresholds: tuple[float, float]
    bilateral_run: np.ndarray
    score: np.ndarray
    tier: np.ndarray


def sustain(active):
    """Return the length of the uninterrupted bilateral run at each sample."""
    lengths = np.zeros(len(active), dtype=int)
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for start, end in edges.reshape(-1, 2):
        lengths[start:end] = end - start
    return lengths


def classify_centers(score, hits, continuous):
    tier = np.zeros(len(score), dtype=int)
    tier[(score >= 0.550) & ((hits >= 2) | continuous)] = 2
    tier[score >= 0.780] = 1
    return tier


def load_grid(video):
    folder = MEDIA / video
    info = read(folder / "source.json")
    receipt = read(folder / "features.json")
    features = folder / "features.npz"
    if (
        (info["original_bytes"], info["original_md5"]) != PINNED[video]
        or info["proxy_fps"] != FPS
        or receipt["proxy_sha256"] != info["proxy_sha256"]
        or digest(features) != receipt["sha256"]
    ):
        raise ValueError(f"Unverified source or temporal features: {video}")
    with np.load(features, allow_pickle=False) as data:
        times, hits, near, far = (data[k] for k in ("t", "hits", "near", "far"))
    frames = np.arange(len(times)) * 2
    # The decimal proxy duration is rounded in its receipt. Frame starts before the
    # true source duration are valid, even if the last frame period ends after it.
    length = min(round(info["proxy_duration"] * FPS), math.ceil(info["duration"] * FPS))
    if (
        not np.allclose(times * FPS, frames, rtol=0, atol=1e-9)
        or len(times) != receipt["motion_samples"]
        or not np.all(np.isfinite(near) & np.isfinite(far))
        or len(hits) != receipt["audio_peaks"]
        or not np.all(np.isfinite(hits))
        or np.any(np.diff(hits) < 0)
        or not 0 < length - frames[-1] <= 2
    ):
        raise ValueError(f"Incomplete source timeline: {video}")

    kernel = np.ones(SUSTAINED_SAMPLES) / SUSTAINED_SAMPLES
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


def preserve_v1(rows, grid):
    preserved = []
    archived = []
    for row in rows:
        idx = row["anchor"] // 2
        if (
            grid.frames[idx] != row["anchor"]
            or round(float(grid.score[idx]), 6) != row["local_score"]
        ):
            raise ValueError(f"v1 score replay mismatch: {row['video_id']} {row['chunk_id']}")
        if grid.tier[idx]:
            preserved.append(dict(row, origin="v1", pool_tier=f"tier_{grid.tier[idx]}"))
            continue
        lo, hi = np.searchsorted(grid.frames, [row["start_frame"], row["end_frame"]])
        inside = np.flatnonzero(grid.tier[lo:hi]) + lo
        if len(inside):
            # v1 offsets and temporal bins depend on the window bounds, not the anchor.
            new_idx = inside[np.argmax(grid.score[inside])]
            preserved.append(
                dict(
                    row,
                    origin="v1",
                    pool_tier=f"tier_{grid.tier[new_idx]}",
                    v1_anchor=row["anchor"],
                    anchor=int(grid.frames[new_idx]),
                    local_score=round(float(grid.score[new_idx]), 6),
                )
            )
        else:
            archived.append(dict(row, reason="no_v2_eligible_center_in_original_window"))
    return preserved, archived


def bounded_window(first, last, left, right, length):
    """Pad a candidate core without crossing neighbors when 5 seconds fit."""
    core_end = last + 1
    span = core_end - first
    padding = min(CONTEXT, (MAX_WINDOW - span) // 2)
    start, end = max(left, first - padding), min(right, core_end + padding)
    if end - start >= MIN_WINDOW:
        return start, end

    smallest = max(0, core_end - MIN_WINDOW)
    largest = min(first, length - MIN_WINDOW)
    if right - left >= MIN_WINDOW:
        smallest = max(smallest, left)
        largest = min(largest, right - MIN_WINDOW)
    else:
        # A narrow gap forces overlap. Include the available gap and keep the core centered.
        smallest = max(smallest, right - MIN_WINDOW)
        largest = min(largest, left)
    start = max(smallest, min(largest, first - (MIN_WINDOW - span) // 2))
    return start, start + MIN_WINDOW


def new_windows(video, length, frames, tier, score, preserved):
    edges = [0]
    for row in preserved:
        edges.extend((row["start_frame"], row["end_frame"]))
    edges.append(length)

    result = []
    uncovered = np.flatnonzero(tier)
    for left, right in zip(edges[::2], edges[1::2], strict=True):
        lo, hi = np.searchsorted(frames[uncovered], [left, right])
        group = uncovered[lo:hi]
        if not len(group):
            continue
        cores = []
        # Keep nearby evidence together and split only where the maximum length requires it.
        for run in np.split(group, np.flatnonzero(np.diff(frames[group]) > MERGE_GAP) + 1):
            while len(run):
                span = int(frames[run[-1]] - frames[run[0]] + 1)
                parts = math.ceil(span / MAX_WINDOW)
                width = math.ceil(span / parts)
                split = np.searchsorted(frames[run], frames[run[0]] + width)
                cores.append(run[:split])
                run = run[split:]

        boundaries = (
            [left]
            + [(int(frames[a[-1]]) + int(frames[b[0]]) + 1) // 2 for a, b in pairwise(cores)]
            + [right]
        )
        for core, a, b in zip(cores, boundaries[:-1], boundaries[1:], strict=True):
            first, last = int(frames[core[0]]), int(frames[core[-1]])
            start, end = bounded_window(first, last, a, b, length)
            anchor_idx = core[np.argmax(score[core])]
            result.append(
                {
                    "video_id": video,
                    "chunk_id": f"v2_{len(result) + 1:03d}",
                    "start_frame": start,
                    "end_frame": end,
                    "anchor": int(frames[anchor_idx]),
                    "local_score": round(float(score[anchor_idx]), 6),
                    "pool_tier": f"tier_{tier[anchor_idx]}",
                    "origin": "new",
                }
            )
    return result


def anchor_features(grid, idx):
    return {
        "hits_3s": int(grid.hit_count[idx]),
        "audio_percentile": round(float(grid.audio_rank[idx]), 6),
        "near_motion_z": round(float(grid.near[idx]), 6),
        "far_motion_z": round(float(grid.far[idx]), 6),
        "near_percentile": round(float(grid.near_rank[idx]), 6),
        "far_percentile": round(float(grid.far_rank[idx]), 6),
        "bilateral": round(float(grid.bilateral[idx]), 6),
        "motion_percentile": round(float(grid.motion_rank[idx]), 6),
        "bilateral_run_samples": int(grid.bilateral_run[idx]),
        "sustained_bilateral": bool(grid.bilateral_run[idx] >= SUSTAINED_SAMPLES),
    }


def validate_video(video, grid, windows):
    frame_counts = np.zeros(grid.length, dtype=int)
    seen = set()
    for row in windows:
        start, end, anchor = (row[k] for k in ("start_frame", "end_frame", "anchor"))
        idx = anchor // 2
        local_id = row["chunk_id"]
        if (
            row["video_id"] != video
            or local_id in seen
            or local_id.startswith(video)
            or not 0 <= start <= anchor < end <= grid.length
            or not MIN_WINDOW <= end - start <= MAX_WINDOW
            or grid.frames[idx] != anchor
            or not grid.tier[idx]
            or row["pool_tier"] != f"tier_{grid.tier[idx]}"
            or row["local_score"] != round(float(grid.score[idx]), 6)
        ):
            raise ValueError(f"Malformed candidate: {row}")
        seen.add(local_id)
        frame_counts[start:end] += 1
    uncovered = grid.frames[(grid.tier > 0) & (frame_counts[grid.frames] == 0)]
    if len(uncovered):
        raise ValueError(
            f"{video}: {len(uncovered)} eligible centers are uncovered: {uncovered[:20]}"
        )
    return frame_counts


def build_pool():
    v1 = read(WORK / "chunks.json")
    if {row["video_id"] for row in v1} != set(PINNED):
        raise ValueError("v1 manifest does not cover the three pinned recordings")
    manifest, archive, counts, grids = [], [], {}, {}
    for video in PINNED:
        grid = grids[video] = load_grid(video)
        old = sorted(
            (row for row in v1 if row["video_id"] == video), key=lambda row: row["start_frame"]
        )
        if any(a["end_frame"] > b["start_frame"] for a, b in pairwise(old)):
            raise ValueError(f"Original v1 windows overlap: {video}")
        retained, removed = preserve_v1(old, grid)
        added = new_windows(video, grid.length, grid.frames, grid.tier, grid.score, retained)
        windows = sorted(retained + added, key=lambda row: (row["start_frame"], row["end_frame"]))
        for row in windows:
            row["anchor_features"] = anchor_features(grid, row["anchor"] // 2)
        coverage = validate_video(video, grid, windows)
        v1_coverage = np.zeros(grid.length, dtype=bool)
        for row in old:
            v1_coverage[row["start_frame"] : row["end_frame"]] = True
        tier1, tier2 = grid.tier == 1, grid.tier == 2
        outside = grid.frames[(tier1 | tier2) & ~v1_coverage[grid.frames]]
        right = -1
        minimum_new = 0
        for frame in outside:
            if frame >= right:
                minimum_new += 1
                right = frame + MAX_WINDOW
        counts[video] = {
            "video_frames": grid.length,
            "scored_centers": len(grid.frames),
            "tier1_centers": int(np.sum(tier1)),
            "tier2_centers": int(np.sum(tier2)),
            "tier2_motion_only_centers": int(np.sum(tier2 & (grid.hit_count < 2))),
            "eligible_centers_outside_v1": int(np.sum((tier1 | tier2) & ~v1_coverage[grid.frames])),
            "minimum_new_windows_if_only_max_duration_constrains": minimum_new,
            "uncovered_eligible_centers": 0,
            "v1_reused_windows": len(retained),
            "v1_reanchored_windows": sum("v1_anchor" in row for row in retained),
            "v1_archived_windows": len(removed),
            "new_windows": len(added),
            "new_windows_by_tier": dict(Counter(row["pool_tier"] for row in added)),
            "windows_by_tier": dict(Counter(row["pool_tier"] for row in windows)),
            "v1_covered_frames": int(np.sum(v1_coverage)),
            "v2_covered_frames": int(np.sum(coverage > 0)),
            "v2_multi_covered_frames": int(np.sum(coverage > 1)),
            "max_frame_overlap": int(np.max(coverage)),
            "bilateral_z_thresholds": list(grid.side_thresholds),
        }
        manifest.extend(windows)
        archive.extend(removed)
    return manifest, archive, counts, grids


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def original_audio_trace(video, grid):
    source = read(MEDIA / video / "source.json")
    original = Path(source["original_path"])
    if original.stat().st_size != source["original_bytes"]:
        raise ValueError(f"Original audio source size changed: {video}")
    caches = []
    for receipt in (OLD / "local").glob("*/prepared.json"):
        asset = read(receipt)["source"]
        if asset["name"] == f"{video}.mp4" and asset["md5"] == source["original_md5"]:
            caches.append(receipt.parent / "local_features.npz")
    if len(caches) != 1:
        raise ValueError(f"Expected one original audio feature cache: {video}")
    with np.load(caches[0], allow_pickle=False) as data:
        if not np.array_equal(data["impacts_sec"], grid.hits):
            raise ValueError(f"Audio features do not match v1 peak times: {video}")
        return original, data["audio_times"], data["audio_scores"]


def audio_magnitudes(original, center_s, hit_times, trace_times, trace_scores):
    """Measure actual 2-4 kHz band levels and original normalized transient strength."""
    start = max(0, center_s - 1.5)
    waveform = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{start:.9f}",
            "-threads",
            "1",
            "-i",
            str(original),
            "-t",
            f"{center_s + 1.5 - start:.9f}",
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-af",
            "aresample=16000,highpass=f=2000,lowpass=f=4000",
            "-c:a",
            "pcm_f32le",
            "-f",
            "f32le",
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    samples = np.frombuffer(waveform, dtype="<f4").astype(float)
    if len(samples) != round(16000 * (center_s + 1.5 - start)) or not np.all(np.isfinite(samples)):
        raise ValueError(f"Incomplete original audio around {center_s:.3f}s in {original.name}")

    lo, hi = np.searchsorted(trace_times, [start, center_s + 1.5])
    if hi <= lo:
        raise ValueError(f"Missing transient features around {center_s:.3f}s in {original.name}")
    window_scores = trace_scores[lo:hi]
    hit_scores = np.interp(hit_times, trace_times, trace_scores)
    return {
        "band_rms_dbfs_3s": round(20 * math.log10(max(1e-7, np.sqrt(np.mean(samples**2)))), 2),
        "band_peak_dbfs_3s": round(20 * math.log10(max(1e-7, np.max(np.abs(samples)))), 2),
        "transient_max_score_3s": round(float(np.max(window_scores)), 5),
        "detected_hit_times_sec": [round(float(t), 3) for t in hit_times],
        "detected_hit_scores": [round(float(s), 5) for s in hit_scores],
    }


def analyze_excluded_points(manifest, grids):
    timeline = read_csv(REVIEW / "timeline.csv")
    points = [
        row
        for row in read_csv(REVIEW / "sampled_points.csv")
        if row["retained"] == "False" and row["activity"] == "擊球進行中"
    ]
    if len(points) != 17:
        raise ValueError(
            f"Expected the 17 pinned v1 excluded and active samples, got {len(points)}"
        )
    coverage = {
        video: validate_video(video, grid, [row for row in manifest if row["video_id"] == video])
        > 0
        for video, grid in grids.items()
    }
    audio = {video: original_audio_trace(video, grid) for video, grid in grids.items()}
    rows = []
    for point in points:
        video = point["video_id"]
        grid = grids[video]
        frame = int(point["point_frame"])
        grid_frame = round(float(point["grid_sec"]) * FPS)
        idx = grid_frame // 2
        old = [
            row
            for row in timeline
            if row["video_id"] == video
            and round(float(row["start_sec"]) * FPS) <= frame < round(float(row["end_sec"]) * FPS)
        ]
        if (
            len(old) != 1
            or old[0]["decision"] != "排除"
            or grid.frames[idx] != grid_frame
            or round(float(grid.score[idx]), 6) != float(point["local_score"])
            or int(grid.hit_count[idx]) != int(point["hits_3s"])
        ):
            raise ValueError(
                f"Point does not match original timeline or features: {point['sample']}"
            )

        candidates = [
            row["chunk_id"]
            for row in manifest
            if row["video_id"] == video and row["start_frame"] <= frame < row["end_frame"]
        ]
        center_s = grid_frame / FPS
        clip_start = max(0, min(grid.length - MIN_WINDOW, frame - MIN_WINDOW // 2))
        hit_lo, hit_hi = np.searchsorted(grid.hits, [center_s - 1.5, center_s + 1.5])
        original, trace_times, trace_scores = audio[video]
        tier = grid.tier[idx]
        rows.append(
            {
                "video_id": video,
                "sample": point["sample"],
                "point_frame": frame,
                "source_sec": round(frame / FPS, 6),
                "activity_label_v1": point["activity"],
                "activity_confidence_v1": float(point["confidence"]),
                "old_excluded_start_sec": float(old[0]["start_sec"]),
                "old_excluded_end_sec": float(old[0]["end_sec"]),
                "v1_audit_decision": point["decision"],
                "v1_local_gate_pass": point["support"] == "True",
                "v1_lowest_selected_score": float(point["lowest_selected"]),
                "grid_sec": round(center_s, 6),
                "local_score": float(point["local_score"]),
                **anchor_features(grid, idx),
                **audio_magnitudes(
                    original, center_s, grid.hits[hit_lo:hit_hi], trace_times, trace_scores
                ),
                "passes_v2_score_floor": bool(grid.score[idx] >= 0.550),
                "passes_v2_tier2_support": bool(
                    grid.hit_count[idx] >= 2 or grid.bilateral_run[idx] >= SUSTAINED_SAMPLES
                ),
                "v2_grid_tier": f"tier_{tier}" if tier else "ineligible",
                "v2_grid_in_candidate": bool(coverage[video][grid_frame]),
                "in_v2_candidate": bool(candidates),
                "v2_candidate_ids": candidates,
                "v2_covered_frames_in_5s_sample": int(
                    coverage[video][clip_start : clip_start + MIN_WINDOW].sum()
                ),
            }
        )
    return rows


def main():
    os.umask(0o077)
    manifest, archive, counts, grids = build_pool()
    path = OUTPUT / "chunks.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Existing v2 manifest differs from the replayed pool")
    else:
        save(path, manifest)
    points = analyze_excluded_points(manifest, grids)
    recovered = sum(row["in_v2_candidate"] for row in points)
    missed = [row for row in points if not row["in_v2_candidate"]]
    report = {
        "frame_intervals": "zero-indexed half-open with a 12 fps CFR review proxy",
        "grid_hz": FPS / 2,
        "score_weights": {"audio_percentile": 0.44, "bilateral": 0.40, "motion_percentile": 0.16},
        "tier_1_min_score": 0.780,
        "tier_2_min_score": 0.550,
        "tier_2_support": (
            "at least 2 peaks in 3s or an uninterrupted bilateral run of at least 9 samples"
        ),
        "bilateral_support": (
            "each unsmoothed contextual robust z value must exceed max(0, that side's video median)"
        ),
        "motion_source": (
            "v1 letterbox-free 160x96 grayscale frame-difference ROIs. Near rows 45:92, "
            "far rows 10:55, both columns 12:150. The fixed regions partially overlap."
        ),
        "window_policy": (
            "Preserve eligible v1 intervals and combine uncovered centers within 4s in each gap. "
            "Split where 15s requires it. Allow overlap only to meet the 5s minimum."
        ),
        "audio_levels": (
            "RMS and peak dBFS of original audio in the grid-centered 3s "
            "after FFmpeg 2-4 kHz band filtering, mono 16 kHz"
        ),
        "transient_scores": (
            "Original cached 2-4 kHz contextual robust z mixture, separate from physical levels"
        ),
        "videos": counts,
        "candidate_count": len(manifest),
        "candidate_counts_by_tier": dict(Counter(row["pool_tier"] for row in manifest)),
        "candidate_counts_by_origin": dict(Counter(row["origin"] for row in manifest)),
        "expected_total_candidates_per_recording": [120, 160],
        "scored_centers": sum(item["scored_centers"] for item in counts.values()),
        "eligible_centers": sum(
            item["tier1_centers"] + item["tier2_centers"] for item in counts.values()
        ),
        "uncovered_eligible_centers": 0,
        "excluded_active_sample_points": len(points),
        "excluded_active_points_v2_grid_eligible": sum(
            row["v2_grid_tier"] != "ineligible" for row in points
        ),
        "excluded_active_points_inside_v2_windows": recovered,
        "still_excluded_active_points_below_score_floor": sum(
            not row["passes_v2_score_floor"] for row in missed
        ),
        "still_excluded_active_points_failing_support": sum(
            not row["passes_v2_tier2_support"] for row in missed
        ),
    }
    save(OUTPUT / "pool_validation.json", report)
    save(OUTPUT / "excluded_active_points.json", points)
    save(OUTPUT / "archived_v1_windows.json", archive)
    print(
        f"{len(manifest)} windows, {report['eligible_centers']} eligible centers all covered, "
        f"{recovered}/{len(points)} previously excluded active points are inside v2 windows",
        flush=True,
    )


if __name__ == "__main__":
    main()
