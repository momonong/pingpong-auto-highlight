"""Plan source-wide timestamp controls and probability samples of candidate windows."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.tt_cluster_distill import features as prior
from research.tt_cluster_distill.intake import stat_key
from research.tt_highlights_v1.common import FPS, digest, read
from research.tt_highlights_v2.pool import Grid, new_windows, validate_video

SEED = 20261129
CONTROLS_PER_VIDEO = 24
CONTROL_SECONDS = 5.0
TICKS_PER_SECOND = 1_000_000
PRIORITY_RATES = {
    "low_local_boundary": 0.65,
    "high_prior_yield": 0.65,
    "standard": 0.22,
    "likely_low_value": 0.10,
}
PRIOR_MIN_LABELS = 10
PRIOR_SCORE = 7
PRIOR_HIGH_YIELD = 0.20
PRIOR_LOW_YIELD = 0.08
RESEARCH_SCORE = 7.5
BOUNDARY_SECONDS = 0.5
BOUNDARY_AUDIO_HITS = 2
BOUNDARY_MOTION_Z = 0.75
SHIFT_RULE = {
    "min_candidates_per_source": 20,
    "baseline_distance_quantile": 0.95,
    "elevated_outlier_rate": 0.20,
    "strong_outlier_rate": 0.35,
    "elevated_standardized_mean_rms": 0.55,
    "elevated_cluster_js_distance": 0.40,
}


def _rng(*identity: str) -> np.random.Generator:
    key = hashlib.sha256(json.dumps([SEED, *identity]).encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:16], "big"))


def _prior_plans(previous_work: Path) -> list[tuple[Path, dict]]:
    plans = [(path, read(path)) for path in sorted(previous_work.glob("waves/*/plan.json"))]
    plans.sort(key=lambda entry: (entry[1]["frozen_at"], entry[0]))
    if not plans:
        raise ValueError(f"No frozen prior candidate plan in {previous_work}")
    return plans


def _feature_series(
    source: dict, work: Path, previous_work: Path, previous: dict | None, legacy: dict
) -> tuple[dict, tuple[np.ndarray, ...]]:
    sha = source["sha256"]
    expected = previous["feature_provenance"] if previous else None
    if expected is not None and expected["origin"] == "verified_v1_cache":
        for folder, receipt in legacy.get((source["size"], source["md5"]), []):
            info, series = prior._cached_features(folder, receipt)
            if info == expected:
                return info, series
        raise ValueError(f"Authenticated legacy temporal features unavailable for {sha}")
    if expected is not None:
        cache = previous_work / "feature_cache" / sha
        info = read(cache / "features.json") if (cache / "features.json").is_file() else None
        features = cache / "features.npz"
        if (
            info != expected
            or info.get("source_sha256") != sha
            or digest(features) != expected["features_sha256"]
        ):
            raise ValueError(f"Authenticated prior temporal features unavailable for {sha}")
        with np.load(features, allow_pickle=False) as data:
            return info, tuple(data[name] for name in ("t", "hits", "near", "far"))

    folder = work / "feature_cache" / sha
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return prior._nvdec_features(source, work)


def _session(source: dict) -> tuple[str, str]:
    explicit = source.get("session_id") or source.get("metadata", {}).get("session_id")
    if isinstance(explicit, str) and explicit.strip():
        return explicit, "source_metadata"
    names = [Path(path).stem for path in [source["video_path"], *source.get("aliases", [])]]
    capture_dates = {name[4:12] for name in names if re.fullmatch(r"PXL_\d{8}_\d+", name)}
    if len(capture_dates) == 1:
        return f"capture-day-{capture_dates.pop()}", "filename_capture_day_proxy"
    return "undated-recordings", "unknown_session_grouped"


def _item_source(source: dict) -> dict:
    return {
        "video_id": source["video_id"],
        "video_path": source["video_path"],
        "source_size": source["size"],
        "source_mtime_ns": source["mtime_ns"],
        "source_sha256": source["sha256"],
        "session_id": source["session_id"],
        "session_basis": source["session_basis"],
    }


def _boundary(grid: Grid, start: float, end: float) -> dict:
    times = grid.frames / FPS
    hit_count, motion_delta = 0, 0.0
    for point in (start, end):
        left, right = point - BOUNDARY_SECONDS, point + BOUNDARY_SECONDS
        n0, n1 = np.searchsorted(grid.hits, [left, right])
        hit_count = max(hit_count, int(n1 - n0))
        a, b, c = np.searchsorted(times, [left, point, right])
        if a < b < c:
            motion_delta = max(
                motion_delta,
                *(
                    abs(float(signal[b:c].mean() - signal[a:b].mean()))
                    for signal in (grid.near, grid.far)
                ),
            )
    return {
        "max_audio_hits": hit_count,
        "max_side_motion_delta_z": motion_delta,
        "audio": hit_count >= BOUNDARY_AUDIO_HITS,
        "motion": motion_delta >= BOUNDARY_MOTION_Z,
    }


def _candidates(source: dict, grid: Grid) -> list[dict]:
    video = source["video_id"]
    windows = new_windows(video, grid.length, grid.frames, grid.tier, grid.score, [])
    validate_video(video, grid, windows)
    windows.sort(key=lambda row: (row["start_frame"], row["end_frame"]))
    shared = _item_source(source)
    result = []
    for i, window in enumerate(windows, 1):
        start, end, anchor = (window[key] / FPS for key in ("start_frame", "end_frame", "anchor"))
        result.append(
            {
                **shared,
                "chunk_id": f"{source['sha256']}_c{i:04d}",
                "kind": "candidate",
                "timestamps": {"start": start, "end": end},
                "anchor_sec": anchor,
                "features_vector": prior._vector(grid, start, end, anchor),
                "boundary_evidence": _boundary(grid, start, end),
            }
        )
    return result


def _values(rows: list[dict], key: str = "features_vector") -> np.ndarray:
    return np.asarray(
        [[row[key][name] for name in prior.FEATURE_NAMES] for row in rows], dtype=float
    ).reshape(-1, len(prior.FEATURE_NAMES))


def _nearest(values: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = np.linalg.norm(values[:, None] - centers[None, :], axis=2)
    labels = distances.argmin(axis=1)
    return labels, distances[np.arange(len(values)), labels]


def _scaling(data: np.ndarray, fallback: tuple[np.ndarray, np.ndarray]) -> tuple:
    if not len(data):
        return fallback
    mean, scale = data.mean(axis=0), data.std(axis=0)
    scale[scale == 0] = 1.0
    return mean, scale


def _shift(
    candidates: list[dict],
    new_sources: list[dict],
    normalized: np.ndarray,
    labels: np.ndarray,
    distances: np.ndarray,
    baseline: np.ndarray,
    baseline_labels: np.ndarray,
    baseline_distances: np.ndarray,
) -> tuple[float, list[dict]]:
    by_source: dict[str, list[int]] = {source["sha256"]: [] for source in new_sources}
    for i, row in enumerate(candidates):
        if row["source_sha256"] in by_source:
            by_source[row["source_sha256"]].append(i)

    limit = float(np.quantile(baseline_distances, SHIFT_RULE["baseline_distance_quantile"]))
    k = prior.TARGET_CLUSTERS
    base_freq = np.bincount(baseline_labels, minlength=k) / len(baseline_labels)
    base_center = baseline.mean(axis=0)
    diagnostics = []
    for source in new_sources:
        sha = source["sha256"]
        indices = by_source[sha]
        count = len(indices)
        identity = {"source_sha256": sha, "video_id": source["video_id"], "candidate_count": count}
        if not count:
            diagnostics.append(
                {
                    **identity,
                    "distance_outlier_rate": None,
                    "standardized_mean_rms": None,
                    "cluster_js_distance": None,
                    "frozen_cluster_counts": [0] * k,
                    "status": "insufficient_candidates",
                }
            )
            continue
        outliers = float((distances[indices] > limit).mean())
        mean_rms = float(np.sqrt(((normalized[indices].mean(axis=0) - base_center) ** 2).mean()))
        counts = np.bincount(labels[indices], minlength=k)
        freq = counts / count
        mixture = (base_freq + freq) / 2
        js_distance = math.sqrt(
            math.fsum(
                float(p) * math.log2(float(p / m)) / 2
                for distribution in (base_freq, freq)
                for p, m in zip(distribution, mixture, strict=True)
                if p > 0
            )
        )
        enough = count >= SHIFT_RULE["min_candidates_per_source"]
        shift = enough and (
            outliers >= SHIFT_RULE["strong_outlier_rate"]
            or (
                mean_rms >= SHIFT_RULE["elevated_standardized_mean_rms"]
                and (
                    outliers >= SHIFT_RULE["elevated_outlier_rate"]
                    or js_distance >= SHIFT_RULE["elevated_cluster_js_distance"]
                )
            )
        )
        diagnostics.append(
            {
                **identity,
                "distance_outlier_rate": outliers,
                "standardized_mean_rms": mean_rms,
                "cluster_js_distance": js_distance,
                "frozen_cluster_counts": counts.tolist(),
                "status": "shift" if shift else ("stable" if enough else "insufficient_candidates"),
            }
        )
    return limit, diagnostics


def _calibrate(
    candidates: list[dict], sources: list[dict], baseline_path: Path, baseline: dict
) -> tuple[list[dict], dict, dict]:
    reference = [row for row in baseline["items"] if row["kind"] == "candidate"]
    values, original = _values(candidates), _values(reference)
    stats, old_groups = baseline["sampling"], baseline["clusters"]
    k = prior.TARGET_CLUSTERS
    if len(old_groups) != k or stats["feature_order"] != list(prior.FEATURE_NAMES):
        raise ValueError("The earliest calibration plan must contain the original six groups")
    mean = np.asarray(stats["feature_mean"])
    scale = np.asarray(stats["feature_scale"])
    centers = (_values(old_groups, "centroid_vector") - mean) / scale
    if (
        not len(original)
        or not all(np.isfinite(column).all() for column in (original, centers, mean, scale))
        or not (scale > 0).all()
    ):
        raise ValueError("Invalid frozen feature standardization")
    ref_norm = (original - mean) / scale
    reference_labels, reference_distances = _nearest(ref_norm, centers)
    old_ids = [group["cluster_id"] for group in old_groups]
    if [old_ids[i] for i in reference_labels] != [row["cluster_id"] for row in reference]:
        raise ValueError("Frozen centroids do not reproduce the original six-group membership")

    norm = (values - mean) / scale
    labels, distances = _nearest(norm, centers)
    known = {s["sha256"] for s in baseline["sources"]}
    limit, diagnostics = _shift(
        candidates,
        [source for source in sources if source["sha256"] not in known],
        norm,
        labels,
        distances,
        ref_norm,
        reference_labels,
        reference_distances,
    )
    pooled_mean, pooled_scale = _scaling(values, (mean, scale))
    baseline_sha = digest(baseline_path)
    frozen_version = "frozen-v1-" + baseline_sha[:12]
    version, names, group_ids = frozen_version, [g["name"] for g in old_groups], old_ids
    parent_labels = reference_labels
    shifted = any(row["status"] == "shift" for row in diagnostics)
    refit_status = "frozen"
    if shifted and len(np.unique(norm, axis=0)) >= k:
        refit_hash = hashlib.sha256(
            json.dumps([baseline_sha, [row["chunk_id"] for row in candidates]]).encode()
        )
        refit_hash.update(values.astype("<f8", copy=False).tobytes())
        version = f"refit-v3-{refit_hash.hexdigest()[:12]}"
        mean, scale = pooled_mean, pooled_scale
        norm = (values - mean) / scale
        _, refit_centers = prior._kmeans(norm, k, _rng("refit", version))
        order = sorted(range(k), key=lambda i: (refit_centers[i, -1], *refit_centers[i]))
        centers = refit_centers[order]
        labels, _ = _nearest(norm, centers)
        parent_labels, _ = _nearest((original - mean) / scale, centers)
        group_ids = [f"{version}/cluster_{i:02d}" for i in range(1, k + 1)]
        names = [
            f"{i:02d} {prior.FEATURE_NAMES[int(np.abs(center).argmax())]}"
            for i, center in enumerate(centers, 1)
        ]
        refit_status = "refit_after_source_shift"
    elif shifted:
        refit_status = "shift_detected_but_insufficient_distinct_vectors"

    groups = []
    for ordinal, (group_id, name) in enumerate(zip(group_ids, names, strict=True)):
        members = np.flatnonzero(labels == ordinal)
        for i in members:
            candidates[i].update(cluster_id=group_id, cluster_version=version)
        overlap = np.bincount(reference_labels[parent_labels == ordinal], minlength=k)
        centroid = (
            old_groups[ordinal]["centroid_vector"]
            if version == frozen_version
            else dict(
                zip(prior.FEATURE_NAMES, (centers[ordinal] * scale + mean).tolist(), strict=True)
            )
        )
        groups.append(
            {
                "cluster_id": group_id,
                "name": name,
                "count": len(members),
                "shortfall_to_20": max(0, 20 - len(members)),
                "centroid_vector": centroid,
                "frozen_baseline_overlap": {
                    old_ids[i]: int(count) for i, count in enumerate(overlap) if count
                },
            }
        )
    calibration = {
        "cluster_version": version,
        "baseline_cluster_version": frozen_version,
        "parent_cluster_version": frozen_version if version != frozen_version else None,
        "baseline_wave_id": baseline["wave_id"],
        "baseline_plan_sha256": baseline_sha,
        "baseline_candidate_count": len(reference),
        "baseline_source_count": len(baseline["sources"]),
        "baseline_feature_mean": stats["feature_mean"],
        "baseline_feature_scale": stats["feature_scale"],
        "baseline_centroids": {g["cluster_id"]: g["centroid_vector"] for g in old_groups},
        "status": refit_status,
        "shift_rule": SHIFT_RULE.copy(),
        "baseline_distance_threshold": limit,
        "source_shift_diagnostics": diagnostics,
        "cluster_lineage": {g["cluster_id"]: g["frozen_baseline_overlap"] for g in groups},
    }
    method = {
        "method": (
            "frozen standardized nearest centroids"
            if version == frozen_version
            else "standardized Euclidean k-means++ with 16 deterministic restarts after shift"
        ),
        "target_clusters": k,
        "observed_clusters": sum(g["count"] > 0 for g in groups),
        "feature_order": list(prior.FEATURE_NAMES),
        "feature_mean": pooled_mean.tolist(),
        "feature_scale": pooled_scale.tolist(),
        "feature_standardization_use": "current population for Spark silhouette",
        "model_feature_mean": mean.tolist(),
        "model_feature_scale": scale.tolist(),
        "model_centroids": {g["cluster_id"]: g["centroid_vector"] for g in groups},
    }
    return [g for g in groups if g["count"]], method, calibration


def _historical(
    candidates: list[dict], historical_rows: list[dict], groups: list[dict]
) -> dict[str, dict]:
    by_id = {row["chunk_id"]: row for row in candidates}
    labels = defaultdict(dict)
    for row in historical_rows:
        candidate = by_id.get(row.get("chunk_id"))
        if candidate is None or row.get("kind") != "candidate":
            continue
        stage = row.get("stage")
        if stage not in {"sol", "astra"}:
            continue
        if (
            row["video_id"] != candidate["video_id"]
            or row["timestamps"] != candidate["timestamps"]
            or row["features_vector"] != candidate["features_vector"]
        ):
            raise ValueError(
                f"Historical label disagrees with candidate identity: {row['chunk_id']}"
            )
        if stage in labels[row["chunk_id"]]:
            raise ValueError(f"Duplicate historical candidate label: {row['chunk_id']} / {stage}")
        labels[row["chunk_id"]][stage] = row

    prior_sol = defaultdict(list)
    for candidate in candidates:
        stages = labels.get(candidate["chunk_id"], {})
        candidate["historical_sample"] = bool(stages)
        candidate["historical_stages"] = sorted(stages)
        sol = stages.get("sol")
        if sol is not None and isinstance(sol["is_rally"], bool):
            prior_sol[candidate["cluster_id"]].append(sol)
    group_stats = {}
    for group in groups:
        cluster_id = group["cluster_id"]
        rows = prior_sol[cluster_id]
        count = len(rows)
        rallies = [row for row in rows if row["is_rally"]]
        proxy = sum(float(row["highlight_score"]) >= PRIOR_SCORE for row in rallies)
        formal = sum(float(row["highlight_score"]) >= RESEARCH_SCORE for row in rallies)
        group_stats[cluster_id] = {
            "sol_count": count,
            "is_rally_count": len(rallies),
            "is_rally_rate": len(rallies) / count if count else None,
            "is_rally_score_at_least_7_count": proxy,
            "is_rally_score_at_least_7_rate": proxy / count if count else None,
            "is_rally_score_at_least_7_5_count": formal,
            "is_rally_score_at_least_7_5_rate": formal / count if count else None,
            "high_prior_yield": count >= PRIOR_MIN_LABELS and proxy / count >= PRIOR_HIGH_YIELD,
            "low_prior_yield": count >= PRIOR_MIN_LABELS and proxy / count <= PRIOR_LOW_YIELD,
        }
        group["historical_sol"] = group_stats[cluster_id]
    return group_stats


def _sample_candidates(candidates: list[dict], group_stats: dict) -> list[dict]:
    by_video, strata = defaultdict(list), defaultdict(list)
    for row in candidates:
        by_video[row["video_id"]].append(row)
    for video_id, rows in by_video.items():
        q25 = float(np.quantile([row["features_vector"]["local_score"] for row in rows], 0.25))
        for row in rows:
            stats = group_stats[row["cluster_id"]]
            evidence = row["boundary_evidence"]
            low_local = row["features_vector"]["local_score"] <= q25
            if low_local and (evidence["audio"] or evidence["motion"]):
                priority = "low_local_boundary"
            elif stats["high_prior_yield"]:
                priority = "high_prior_yield"
            elif stats["low_prior_yield"] or low_local:
                priority = "likely_low_value"
            else:
                priority = "standard"
            row.update(sample_priority=priority, local_score_q25=q25)
            strata[video_id, row["cluster_id"], priority].append(row)

    summaries = []
    for (video_id, cluster_id, priority), rows in sorted(strata.items()):
        stratum = f"{video_id}/{cluster_id}/{priority}"
        population = len(rows)
        count = min(population, math.ceil(PRIORITY_RATES[priority] * population))
        selected = set(_rng("candidates", stratum).choice(population, count, replace=False))
        for i, row in enumerate(rows):
            row.update(
                sample_stratum=stratum,
                sample_stratum_population=population,
                sample_stratum_sample_count=count,
                inclusion_probability=count / population,
                designed_v3_sample=i in selected,
                selected=bool(i in selected or row["historical_sample"]),
            )
        summaries.append(
            {
                "sample_stratum": stratum,
                "video_id": video_id,
                "cluster_id": cluster_id,
                "sample_priority": priority,
                "population": population,
                "sample_count": count,
            }
        )
    return summaries


def _controls(source: dict, candidates: list[dict], grid: Grid) -> list[dict]:
    sha, duration = source["sha256"], source["duration"]
    count = CONTROLS_PER_VIDEO
    ticks = math.ceil(duration * TICKS_PER_SECOND)
    if ticks < count:
        raise ValueError(f"Source timeline is too short for {count} independent controls: {sha}")
    width = min(CONTROL_SECONDS, duration)
    rng = _rng("timestamps", sha)
    shared = _item_source(source)
    result = []
    for i in range(count):
        left, right = i * ticks // count, (i + 1) * ticks // count
        tick = int(rng.integers(left, right))
        point = tick / TICKS_PER_SECOND
        start = max(0.0, min(point - width / 2, duration - width))
        end = min(duration, start + width)
        ranges = [
            {"chunk_id": row["chunk_id"], **row["timestamps"]}
            for row in candidates
            if row["timestamps"]["start"] <= point < row["timestamps"]["end"]
        ]
        left_sec = left / TICKS_PER_SECOND
        right_sec = min(duration, right / TICKS_PER_SECOND)
        result.append(
            {
                **shared,
                "chunk_id": f"{sha}_v3_t{i + 1:02d}_{tick}",
                "cluster_id": "control",
                "kind": "control",
                "timestamps": {"start": start, "end": end},
                "point_sec": point,
                "point_tick_us": tick,
                "in_candidate": bool(ranges),
                "containing_candidate_ids": [row["chunk_id"] for row in ranges],
                "containing_candidates": ranges,
                "label_scope": "central_point_only",
                "features_vector": prior._vector(grid, start, end, point),
                "sample_stratum": f"{source['video_id']}/timeline/{i + 1:02d}",
                "sample_stratum_population": right - left,
                "sample_stratum_sample_count": 1,
                "sample_stratum_weight_seconds": right_sec - left_sec,
                "point_stratum": {"start": left_sec, "end": right_sec},
                "inclusion_probability": 1 / (right - left),
                "historical_sample": False,
                "designed_v3_sample": True,
                "selected": True,
            }
        )
    return result


def prepare_corpus(
    sources: list[dict], work: Path, previous_work: Path, historical_rows: list[dict]
) -> dict:
    """Create the full-corpus plan from authenticated originals and the frozen calibration."""
    if not sources:
        raise ValueError("The source list is empty")
    work, previous_work = Path(work).resolve(), Path(previous_work).resolve()
    if work == previous_work or work.is_relative_to(previous_work):
        raise ValueError("Full-corpus work must be separate from the previous experiment")
    plans = _prior_plans(previous_work)
    baseline_path, baseline = plans[0]
    previous_sources = {
        source["sha256"]: source for _, plan in reversed(plans) for source in plan["sources"]
    }
    frozen_items = {
        row["chunk_id"]: row
        for _, plan in reversed(plans)
        for row in plan["items"]
        if row["kind"] == "candidate"
    }
    legacy = prior._previous_caches()
    source_rows, candidates, controls, gaps = [], [], [], []
    seen_ids, seen_contents = set(), set()
    for requested in sorted(sources, key=lambda row: row["video_id"]):
        signature = stat_key(Path(requested["video_path"]))
        source = prior._source_identity(requested)
        sha, video = source["sha256"], source["video_id"]
        if video in seen_ids or sha in seen_contents:
            raise ValueError(f"Duplicate source identity or content: {video}")
        seen_ids.add(video)
        seen_contents.add(sha)
        previous = previous_sources.get(sha)
        source["session_id"], source["session_basis"] = _session(source)
        info, series = _feature_series(source, work, previous_work, previous, legacy)
        if stat_key(Path(source["video_path"])) != signature:
            raise ValueError(f"Original changed while preparing temporal features: {video}")
        if not math.isfinite(info["duration"]) or info["duration"] <= 0:
            raise ValueError(f"Invalid recording duration for {video}")
        grid = prior._make_grid(series, info)
        windows = _candidates(source, grid) if grid.length >= prior.MIN_WINDOW else []
        if previous and (
            len(windows) != previous["candidate_count"]
            or any(
                frozen_items.get(row["chunk_id"], {}).get(key) != row[key]
                for row in windows
                for key in (
                    "video_id",
                    "source_sha256",
                    "timestamps",
                    "anchor_sec",
                    "features_vector",
                )
            )
        ):
            raise ValueError(
                f"Authenticated features did not reproduce historical candidates: {video}"
            )

        duration = info["duration"]
        exclusions = prior._gaps(windows, duration)
        excluded = math.fsum(b - a for a, b in exclusions)
        source.update(
            duration=duration,
            candidate_count=len(windows),
            candidate_coverage_seconds=duration - excluded,
            excluded_seconds=excluded,
            feature_provenance=info,
        )
        source_rows.append(source)
        candidates.extend(windows)
        controls.extend(_controls(source, windows, grid))
        gaps.extend(exclusions)

    groups, method, calibration = _calibrate(candidates, source_rows, baseline_path, baseline)
    history = _historical(candidates, historical_rows, groups)
    strata = _sample_candidates(candidates, history)
    selected_by_group = defaultdict(list)
    designed_by_group = defaultdict(list)
    for row in candidates:
        if row["selected"]:
            selected_by_group[row["cluster_id"]].append(row)
        if row["designed_v3_sample"]:
            designed_by_group[row["cluster_id"]].append(row)
    version = calibration["cluster_version"]
    for row in controls:
        row["cluster_version"] = version
    for group in groups:
        cluster_id = group["cluster_id"]
        count = len(designed_by_group[cluster_id])
        group.update(
            selected_count=len(selected_by_group[cluster_id]),
            designed_v3_count=count,
            cluster_sampling_rate=count / group["count"],
        )
    return {
        "sources": source_rows,
        "items": candidates + controls,
        "clusters": groups,
        "cluster_version": version,
        "calibration": calibration,
        "seed": SEED,
        "sampling": {
            **method,
            "candidate_sample_method": "stratified simple random sampling without replacement",
            "candidate_strata": strata,
            "candidate_priority_rates": PRIORITY_RATES.copy(),
            "historical_priority_rule": {
                "stage": "sol",
                "min_labels": PRIOR_MIN_LABELS,
                "positive": "is_rally and highlight_score >= 7",
                "high_prior_yield_rate": PRIOR_HIGH_YIELD,
                "low_prior_yield_rate": PRIOR_LOW_YIELD,
                "formal_separate_score_threshold": RESEARCH_SCORE,
            },
            "candidate_boundary_rule": {
                "local_score_quantile": 0.25,
                "edge_neighborhood_seconds_each_side": BOUNDARY_SECONDS,
                "edge_audio_count_threshold": BOUNDARY_AUDIO_HITS,
                "edge_side_motion_delta_z_threshold": BOUNDARY_MOTION_Z,
            },
            "control_sample_method": (
                "one feature-blind uniform microsecond per chronological stratum of each original"
            ),
            "target_controls_per_video": CONTROLS_PER_VIDEO,
            "target_controls": CONTROLS_PER_VIDEO * len(source_rows),
            "actual_controls": len(controls),
            "control_window_seconds": CONTROL_SECONDS,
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
