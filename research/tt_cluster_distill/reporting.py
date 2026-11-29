"""Offline cluster analysis and original-speed highlight publishing."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from research.tt_highlights_v1.common import ASTRA, SOL

HIGHLIGHT_THRESHOLD = 7.5
LIMIT = 10
RENDER_FORMAT = "original-speed-720p30-h264-aac-v1"
REPORT = "cluster_analysis_report.md"
METRICS = "cluster_analysis_metrics.json"
MANIFEST = "cluster_top_highlights_manifest.json"
VIDEO = "cluster_top_highlights.mp4"


def _write(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        tmp = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _save(path: Path, value: dict) -> None:
    _write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _key(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _load_rows(dataset: Path, items: dict) -> tuple[dict, str]:
    digest = hashlib.sha256()
    labels: dict = defaultdict(dict)
    if not dataset.is_file():
        raise FileNotFoundError(f"Missing label dataset: {dataset}")
    with dataset.open("rb") as source:
        for line_number, raw in enumerate(source, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            chunk_id, tier = row["chunk_id"], row["model_tier"]
            item = items.get(chunk_id)
            if item is None or tier not in (SOL, ASTRA) or tier in labels[chunk_id]:
                raise ValueError(f"Unknown chunk or duplicate/unknown model in line {line_number}")
            if row.get("video_id", item["video_id"]) != item["video_id"]:
                raise ValueError(f"Source disagrees with plan in line {line_number}")
            score, confidence = row.get("highlight_score"), row.get("confidence")
            if (
                type(row.get("is_rally")) is not bool
                or not (_number(score) and 0 <= score <= 10)
                or not (_number(confidence) and 0 <= confidence <= 1)
            ):
                raise ValueError(f"Invalid rally label in line {line_number}")
            if row.get("target_is_rally") is not None and type(row["target_is_rally"]) is not bool:
                raise ValueError(f"Invalid control center label in line {line_number}")
            labels[chunk_id][tier] = row
    return labels, digest.hexdigest()


def _rate(numerator: int, denominator: int, *, interval: bool = False) -> dict:
    proportion = numerator / denominator if denominator else None
    result = dict(numerator=numerator, denominator=denominator, proportion=proportion)
    if interval:
        band = None
        if proportion is not None:
            z = 1.959963984540054
            adjustment = 1 + z**2 / denominator
            center = (proportion + z**2 / (2 * denominator)) / adjustment
            radius = (
                z
                * math.sqrt(
                    (proportion * (1 - proportion) + z**2 / (4 * denominator)) / denominator
                )
                / adjustment
            )
            band = [max(0.0, center - radius), min(1.0, center + radius)]
        result["wilson_95"] = band
    return result


def _highlight(row: dict) -> bool:
    return row["is_rally"] and row["highlight_score"] >= HIGHLIGHT_THRESHOLD


def _group_metrics(group: list, ratings: dict) -> dict:
    reviewed = [ratings[item["chunk_id"]] for item in group if item["chunk_id"] in ratings]
    planned = sum(bool(item["selected"]) for item in group)
    completed_planned = sum(item["selected"] and item["chunk_id"] in ratings for item in group)
    return {
        "pool": len(group),
        "planned_sample": planned,
        "reviewed": len(reviewed),
        "reviewed_by_source": dict(
            Counter(item["video_id"] for item in group if item["chunk_id"] in ratings)
        ),
        "coverage": _rate(len(reviewed), len(group)),
        "plan_completion": _rate(completed_planned, planned),
        "rally": _rate(sum(row["is_rally"] for row in reviewed), len(reviewed), interval=True),
        "highlight": _rate(sum(map(_highlight, reviewed)), len(reviewed), interval=True),
    }


def _control_metrics(group: list, ratings: dict) -> dict:
    result = _group_metrics(group, ratings)
    centers = [
        ratings[item["chunk_id"]]["target_is_rally"]
        for item in group
        if item["chunk_id"] in ratings
        and type(ratings[item["chunk_id"]].get("target_is_rally")) is bool
    ]
    result["target_rally"] = _rate(sum(centers), len(centers), interval=True)
    result["unknown_target"] = result["reviewed"] - len(centers)
    result["window_highlight"] = result["highlight"]
    return result


def _wave_ids(plan: dict, items: dict) -> dict:
    wave_ids = {item["wave_id"] for item in items.values() if item.get("wave_id")}
    if plan.get("wave_id"):
        wave_ids.add(plan["wave_id"])
    waves = sorted(wave_ids)
    width = 8
    while len({wave[:width] for wave in waves}) < len(waves):
        width += 1
    return {wave: wave[:width] for wave in waves}


def _paired_reviews(group: list, labels: dict) -> dict:
    pairs = 0
    differences = []
    for item in group:
        tiers = labels.get(item["chunk_id"], {})
        if SOL not in tiers or ASTRA not in tiers:
            continue
        pairs += 1
        sol, astra = tiers[SOL], tiers[ASTRA]
        rally_flip = sol["is_rally"] != astra["is_rally"]
        highlight_flip = _highlight(sol) != _highlight(astra)
        score_gap = round(abs(sol["highlight_score"] - astra["highlight_score"]), 6)
        if rally_flip or score_gap:
            differences.append(
                {
                    "chunk_id": item["chunk_id"],
                    "rally_flip": rally_flip,
                    "highlight_flip": highlight_flip,
                    "score_gap": score_gap,
                    "sol_score": sol["highlight_score"],
                    "astra_score": astra["highlight_score"],
                    "material": rally_flip or highlight_flip or score_gap >= 1,
                }
            )
    differences.sort(
        key=lambda row: (
            not row["rally_flip"],
            not row["highlight_flip"],
            -row["score_gap"],
            row["chunk_id"],
        )
    )
    return {
        "pairs": pairs,
        "rally_flips": sum(row["rally_flip"] for row in differences),
        "highlight_flips": sum(row["highlight_flip"] for row in differences),
        "material_disagreements": sum(row["material"] for row in differences),
        "any_disagreements": len(differences),
        "differences": differences,
    }


def _expansion_priorities(clusters: list) -> list:
    observed = [cluster for cluster in clusters if cluster["highlight"]["denominator"]]
    if not observed:
        return []
    ranked = sorted(
        observed,
        key=lambda cluster: (
            -cluster["highlight"]["proportion"],
            -cluster["reviewed"],
            cluster["cluster_id"],
        ),
    )
    decisions = []
    if ranked[0]["highlight"]["numerator"]:
        decisions.append(
            {"cluster_id": ranked[0]["cluster_id"], "basis": "observed_highlight_yield"}
        )
    other = [
        cluster
        for cluster in observed
        if not decisions or cluster["cluster_id"] != decisions[0]["cluster_id"]
    ]
    if other:
        gap = max(
            other,
            key=lambda cluster: (
                cluster["pool"] - cluster["reviewed"],
                -cluster["reviewed"],
                cluster["cluster_id"],
            ),
        )
        if gap["pool"] > gap["reviewed"] or not decisions:
            decisions.append({"cluster_id": gap["cluster_id"], "basis": "coverage_gap"})
    return decisions


def _distillation_priority(clusters: list) -> str | None:
    differing = [cluster for cluster in clusters if cluster["paired_reviews"]["any_disagreements"]]
    if not differing:
        return None
    return min(
        differing,
        key=lambda cluster: (
            -cluster["paired_reviews"]["material_disagreements"],
            -cluster["paired_reviews"]["any_disagreements"],
            -cluster["paired_reviews"]["pairs"],
            cluster["cluster_id"],
        ),
    )["cluster_id"]


def _metrics(plan: dict, items: dict, labels: dict, usage: dict, dataset_sha256: str) -> dict:
    sol = {chunk: tiers[SOL] for chunk, tiers in labels.items() if SOL in tiers}
    final = {chunk: tiers.get(ASTRA) or tiers[SOL] for chunk, tiers in labels.items()}
    astra_count = sum(ASTRA in tiers for tiers in labels.values())
    controls = [item for item in items.values() if item["kind"] == "control"]
    grouped: dict = defaultdict(list)
    for item in items.values():
        if item["kind"] == "candidate":
            grouped[item["cluster_id"]].append(item)

    waves = _wave_ids(plan, items)
    clusters = []
    for cluster in plan["clusters"]:
        group = grouped.pop(cluster["cluster_id"], [])
        if cluster["count"] != len(group):
            raise ValueError(f"Candidate pool count differs for cluster {cluster['cluster_id']}")
        prefix = cluster["cluster_id"].partition("/")[0]
        wave_id = group[0].get("wave_id") if group else None
        wave_id = wave_id or plan.get("wave_id") or (prefix if prefix in waves else None)
        clusters.append(
            {
                "cluster_id": cluster["cluster_id"],
                "name": cluster["name"],
                "wave_id": wave_id,
                "paired_reviews": _paired_reviews(group, labels),
                "centroid_vector": cluster.get("centroid_vector"),
                "shortfall_to_20": cluster.get("shortfall_to_20"),
                **_group_metrics(group, sol),
                "final": _group_metrics(group, final),
                "astra_reviewed": sum(ASTRA in labels.get(item["chunk_id"], {}) for item in group),
            }
        )
    if grouped:
        raise ValueError("Candidate items reference cluster IDs that are missing from the plan")

    return {
        "schema_version": 1,
        "dataset_sha256": dataset_sha256,
        "sources": plan["sources"],
        "waves": waves,
        "expansion_priorities": _expansion_priorities(clusters),
        "distillation_priority": _distillation_priority(clusters),
        "sampling": plan.get("sampling", {}),
        "local_quality": plan.get("local_quality", []),
        "source_coverage": plan.get("coverage", {}),
        "sampling_seed": plan.get("seed"),
        "planned_by_kind": dict(
            Counter(item["kind"] for item in items.values() if item["selected"])
        ),
        "sol_rows": len(sol),
        "astra_rows": astra_count,
        "labeled_windows": len(final),
        "highlight_threshold": HIGHLIGHT_THRESHOLD,
        "candidate_clusters": clusters,
        "controls": {
            **_control_metrics(controls, sol),
            "final": _control_metrics(controls, final),
            "by_source": {
                video_id: _control_metrics(
                    [item for item in controls if item["video_id"] == video_id], sol
                )
                for video_id in dict.fromkeys(item["video_id"] for item in controls)
            },
        },
        "usage": usage,
        "labels": [
            {
                "chunk_id": item["chunk_id"],
                "cluster_id": item["cluster_id"],
                "video_id": item["video_id"],
                "kind": item["kind"],
                "wave_id": item.get("wave_id") or plan.get("wave_id"),
                "selected": item["selected"],
                "timestamps": item["timestamps"],
                "point_sec": item.get("point_sec"),
                "excluded_interval": item.get("excluded_interval"),
                "window_inside_exclusion": item.get("window_inside_exclusion"),
                "features_vector": item.get("features_vector"),
                "final_model_tier": final.get(item["chunk_id"], {}).get("model_tier"),
                "model_labels": labels.get(item["chunk_id"], {}),
            }
            for item in items.values()
        ],
    }


def _action(row: dict) -> str:
    value = row.get("evidence_summary") or row.get("reasoning_cot") or ""
    compact = " ".join(value.split())
    # Keep the leading observable action in the table. The dataset retains the full summary.
    if len(compact) <= 135:
        return compact
    stop = max(compact.rfind(punctuation, 0, 135) for punctuation in "。\uff01\uff1f.!?")
    return compact[: stop + 1] if stop >= 35 else compact[:134].rstrip() + "…"


CASE_TITLES = {
    "selected_highlight": "入選高分（≥7.5）",
    "rejected_candidate": "候選遭退",
    "control_rally": "排除區中心判有球",
    "control_no_rally": "排除區中心判無球",
}


def _case_examples(items: dict, labels: dict, cuts: list) -> dict:
    examples = {name: [] for name in CASE_TITLES}

    def example(chunk_id: str) -> dict:
        item = items[chunk_id]
        tiers = labels[chunk_id]
        row = tiers.get(ASTRA) or tiers[SOL]
        features = item.get("features_vector") or {}
        return {
            "chunk_id": chunk_id,
            "video_name": Path(item["video_path"]).name,
            "wave_id": item.get("wave_id"),
            "timestamps": item["timestamps"],
            "point_sec": item.get("point_sec"),
            "audio_peaks_per_sec": features.get("audio_peaks_per_sec"),
            "local_score": features.get("local_score"),
            "model_tier": row["model_tier"],
            "is_rally": row["is_rally"],
            "highlight_score": row["highlight_score"],
            "target_is_rally": row.get("target_is_rally"),
            "center_activity": row.get("center_activity"),
            "reason": _action(row),
        }

    examples["selected_highlight"] = [
        example(cut["chunk_id"]) for cut in cuts if cut["highlight_score"] >= HIGHLIGHT_THRESHOLD
    ][:2]
    rejected, center_true, center_false = [], [], []
    for chunk_id, tiers in labels.items():
        item = items[chunk_id]
        row = tiers.get(ASTRA) or tiers[SOL]
        if item["kind"] == "candidate" and not row["is_rally"]:
            score = (item.get("features_vector") or {}).get("local_score")
            rejected.append((-(score if _number(score) else -1), -row["confidence"], chunk_id))
        elif item["kind"] == "control":
            target = row.get("target_is_rally")
            if target is True:
                center_true.append((-row["confidence"], chunk_id))
            elif target is False:
                center_false.append((-row["confidence"], chunk_id))
    for key, values in (
        ("rejected_candidate", rejected),
        ("control_rally", center_true),
        ("control_no_rally", center_false),
    ):
        examples[key] = [example(value[-1]) for value in sorted(values)[:2]]
    return examples


def _valid_times(start, end) -> bool:
    return _number(start) and _number(end) and 0 <= start < end and end - start >= 1 / 30


def _select_cuts(items: dict, labels: dict) -> tuple[list, list, int]:
    rated = [tiers.get(ASTRA) or tiers[SOL] for tiers in labels.values()]
    rallies = [row for row in rated if row["is_rally"]]
    rallies.sort(
        key=lambda row: (
            -row["highlight_score"],
            row["model_tier"] != ASTRA,
            -row["confidence"],
            row["chunk_id"],
        )
    )
    cuts: list[dict] = []
    skipped: list[dict] = []
    for row in rallies:
        item = items[row["chunk_id"]]
        video_id = item["video_id"]
        window_start, window_end = item["timestamps"]["start"], item["timestamps"]["end"]
        if not _valid_times(window_start, window_end):
            skipped.append({"chunk_id": row["chunk_id"], "reason": "invalid_window_timestamps"})
            continue
        precise_start, precise_end = row.get("precise_start_sec"), row.get("precise_end_sec")
        exact_cut = (
            _valid_times(precise_start, precise_end)
            and window_start <= precise_start < precise_end <= window_end
        )
        start, end = (precise_start, precise_end) if exact_cut else (window_start, window_end)
        overlap = next(
            (
                cut["chunk_id"]
                for cut in cuts
                if cut["video_id"] == video_id
                and max(cut["render_start_sec"], start) < min(cut["render_end_sec"], end)
            ),
            None,
        )
        if overlap:
            skipped.append(
                {
                    "chunk_id": row["chunk_id"],
                    "reason": "overlap_in_same_source",
                    "kept_chunk_id": overlap,
                }
            )
            continue
        if len(cuts) == LIMIT:
            skipped.append({"chunk_id": row["chunk_id"], "reason": "rank_limit"})
            continue
        cuts.append(
            {
                "rank": len(cuts) + 1,
                "chunk_id": row["chunk_id"],
                "video_id": video_id,
                "video_path": item["video_path"],
                "video_name": Path(item["video_path"]).name,
                "kind": item["kind"],
                "cluster_id": item["cluster_id"],
                "wave_id": item.get("wave_id"),
                "model_tier": row["model_tier"],
                "highlight_score": row["highlight_score"],
                "confidence": row["confidence"],
                "rally_type": row.get("rally_type"),
                "tags": row.get("tags", []),
                "precise_start_sec": precise_start if exact_cut else None,
                "precise_end_sec": precise_end if exact_cut else None,
                "render_start_sec": start,
                "render_end_sec": end,
                "cut_basis": "model_boundaries" if exact_cut else "review_window_preview",
                "boundary_note": row.get("boundary_note"),
                "action": _action(row),
            }
        )
    return cuts, skipped, len(rallies)


def _exec(args: list[str]) -> str:
    try:
        process = subprocess.run(
            args, capture_output=True, encoding="utf-8", errors="replace", timeout=300
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{args[0]} timed out after 300 seconds") from error
    if process.returncode:
        raise RuntimeError(
            f"{args[0]} returned {process.returncode}: {process.stderr.strip()[-1200:]}"
        )
    return process.stdout


def _probe(path: Path) -> tuple[dict, dict | None, float]:
    data = json.loads(
        _exec(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,avg_frame_rate,pix_fmt,sample_rate,channels,"
                "duration:format=duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    video = next((stream for stream in data["streams"] if stream["codec_type"] == "video"), None)
    audio = next((stream for stream in data["streams"] if stream["codec_type"] == "audio"), None)
    if video is None:
        raise ValueError(f"No video stream in {path}")
    duration = float(data["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration for {path}")
    return video, audio, duration


def _verify_video(path: Path, expected: float, tolerance: float) -> dict:
    video, audio, duration = _probe(path)
    video_ok = (video["codec_name"], video["width"], video["height"], video["pix_fmt"]) == (
        "h264",
        1280,
        720,
        "yuv420p",
    ) and abs(float(Fraction(video["avg_frame_rate"])) - 30) <= 0.3
    audio_ok = audio and (audio["codec_name"], audio["sample_rate"], audio["channels"]) == (
        "aac",
        "48000",
        2,
    )
    video_duration = float(video.get("duration", duration))
    audio_duration = float(audio.get("duration", duration)) if audio else 0
    if (
        not video_ok
        or not audio_ok
        or any(
            abs(span - expected) > tolerance for span in (duration, video_duration, audio_duration)
        )
    ):
        raise ValueError(
            f"Output format/timeline mismatch in {path.name}: expected {expected:.6f}s, "
            f"container {duration:.6f}s, video {video_duration:.6f}s, audio {audio_duration:.6f}s"
        )
    _exec(
        [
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
            "0:v:0",
            "-map",
            "0:a:0",
            "-threads",
            "2",
            "-f",
            "null",
            "-",
        ]
    )
    return {
        "sha256": _digest(path),
        "duration_sec": duration,
        "verification": {
            "ffprobe": {"video": video, "audio": audio},
            "complete_decode": True,
        },
    }


def _cached(path: Path, receipt: Path, key: str) -> dict | None:
    if not path.is_file() or not receipt.is_file():
        return None
    try:
        record = json.loads(receipt.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if record.get("key") == key and record.get("sha256") == _digest(path):
        return record
    return None


def _source_info(source: dict, cut: dict) -> dict:
    path = Path(source.get("video_path") or cut["video_path"]).resolve(strict=True)
    if path != Path(cut["video_path"]).resolve(strict=True):
        raise ValueError(f"Cut references a different original recording: {cut['chunk_id']}")
    stat = path.stat()
    planned_stat = (("size", stat.st_size), ("mtime_ns", stat.st_mtime_ns))
    if any(key in source and source[key] != value for key, value in planned_stat):
        raise ValueError(f"Original file metadata differs from the plan: {path.name}")
    video, audio, duration = _probe(path)
    if video.get("duration") not in (None, "N/A"):
        # An audio tail can extend the container beyond its last video frame.
        duration = min(duration, float(video["duration"]))
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
        "device": stat.st_dev,
        "md5": source.get("md5"),
        "sha256": source.get("sha256"),
        "duration": duration,
        "audio_mode": "source_audio" if audio else "silent_source",
    }


def _render_clip(cut: dict, source: dict, cache: Path) -> tuple[Path, dict]:
    start, end = cut["render_start_sec"], cut["render_end_sec"]
    if start >= source["duration"] or end > source["duration"] + 0.001:
        raise ValueError(f"Cut is outside the original video: {cut['chunk_id']}")
    end = min(end, source["duration"])
    if not _valid_times(start, end):
        raise ValueError(f"Cut is too short to render: {cut['chunk_id']}")
    cut["render_end_sec"] = end
    duration = end - start
    key = _key([source, start, end, RENDER_FORMAT])
    output, receipt = cache / f"{key}.mp4", cache / f"{key}.json"
    if existing := _cached(output, receipt, key):
        return output, existing

    with tempfile.TemporaryDirectory(dir=cache) as directory:
        target = Path(directory) / "cut.mp4"
        args = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-y",
            "-ss",
            f"{start:.9f}",
            "-threads",
            "3",
            "-i",
            source["path"],
        ]
        audio_mode = source["audio_mode"]
        if audio_mode == "silent_source":
            args.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
        args.extend(
            [
                "-t",
                f"{duration:.9f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0" if audio_mode == "source_audio" else "1:a:0",
            ]
        )
        if audio_mode == "source_audio":
            args.extend(["-af", "aresample=48000:async=1:first_pts=0,apad"])
        _exec(
            [
                *args,
                "-filter_threads",
                "2",
                "-vf",
                "fps=30,scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1",
                "-c:v",
                "libx264",
                "-threads:v",
                "3",
                "-crf",
                "19",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(target),
            ]
        )
        record = {
            "key": key,
            "audio_mode": audio_mode,
            **_verify_video(target, duration, 0.15),
        }
        target.replace(output)
    _save(receipt, record)
    return output, record


def _render(cuts: list, sources: dict, reports: Path, work: Path) -> dict:
    cache = work / "cluster-renders"
    cache.mkdir(parents=True, exist_ok=True)
    source_cache: dict = {}
    parts = []
    for cut in cuts:
        video_id = cut["video_id"]
        if video_id not in source_cache:
            source_cache[video_id] = _source_info(sources[video_id], cut)
        source = source_cache[video_id]
        if Path(cut["video_path"]).resolve() != Path(source["path"]):
            raise ValueError(f"Multiple original paths for one recording: {video_id}")
        output, record = _render_clip(cut, source, cache)
        cut.update(
            {
                "audio_mode": record["audio_mode"],
                "actual_duration_sec": record["duration_sec"],
                "clip_sha256": record["sha256"],
                "source_md5": source["md5"],
                "source_sha256": source["sha256"],
            }
        )
        parts.append((output, record))

    key = _key([RENDER_FORMAT, [record["sha256"] for _, record in parts]])
    target = reports / VIDEO
    receipt = cache / f"reel-{key}.json"
    if existing := _cached(target, receipt, key):
        return existing

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache) as concat:
        concat.write("ffconcat version 1.0\n")
        for path, _ in parts:
            # Cache basenames are hex digests. Relative paths keep unusual directory names safe.
            concat.write(f"file {path.name}\n")
        concat.flush()
        with tempfile.TemporaryDirectory(dir=reports) as directory:
            temporary = Path(directory) / VIDEO
            _exec(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "1",
                    "-i",
                    concat.name,
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:v",
                    "copy",
                    "-af",
                    "aresample=48000:async=1:min_hard_comp=0.015:first_pts=0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-movflags",
                    "+faststart",
                    str(temporary),
                ]
            )
            expected = sum(cut["render_end_sec"] - cut["render_start_sec"] for cut in cuts)
            record = {
                "key": key,
                "status": "ready",
                "file": VIDEO,
                "playback_speed": 1,
                "clip_count": len(cuts),
                **_verify_video(temporary, expected, 0.45),
            }
            temporary.replace(target)
    _save(receipt, record)
    return record


def _cell(value) -> str:
    return " ".join(str(value).split()).replace("|", r"\|")


def _rate_text(rate: dict) -> str:
    counts = f"{rate['numerator']}/{rate['denominator']}"
    if rate["proportion"] is None:
        return counts + "（無法估計）"
    value = f"{counts}（{rate['proportion']:.1%}）"
    if band := rate.get("wilson_95"):
        value += f"，{band[0]:.1%} 至 {band[1]:.1%}"
    return value


def _cluster_table(clusters: list, waves: dict, *, final: bool = False) -> list[str]:
    rows = [
        "| 波次 | 群組 | 候選池 | 計畫抽樣 | 已標註 | 池覆蓋 | 計畫完成 |"
        " 回合率 | 精華率（≥7.5） |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cluster in clusters:
        data = cluster["final"] if final else cluster
        name = _cell(cluster["name"])
        wave = waves.get(cluster["wave_id"], "")
        rows.append(
            f"| {wave} | {name} | {data['pool']} | {data['planned_sample']} | {data['reviewed']} | "
            f"{_rate_text(data['coverage'])} | {_rate_text(data['plan_completion'])} | "
            f"{_rate_text(data['rally'])} | {_rate_text(data['highlight'])} |"
        )
    return rows


def _decision_notes(metrics: dict) -> list:
    clusters = {cluster["cluster_id"]: cluster for cluster in metrics["candidate_clusters"]}
    waves = metrics["waves"]

    def name(cluster: dict) -> str:
        return " ".join(filter(None, (waves.get(cluster["wave_id"]), cluster["name"])))

    lines = []
    for decision in metrics["expansion_priorities"]:
        cluster = clusters[decision["cluster_id"]]
        observed = _rate_text(cluster["highlight"])
        unreviewed = cluster["pool"] - cluster["reviewed"]
        action = "先補本波同群的未審視窗" if unreviewed else "先補其他場次的同類視窗"
        if decision["basis"] == "observed_highlight_yield":
            topic = "優先補精華樣本"
        else:
            topic = "優先確認覆蓋"
        lines.append(
            f"- {topic}。{name(cluster)} 的 Sol 精華率為 {observed}，"
            f"候選池還有 {unreviewed} 窗未經 Sol 審查。{action}。"
        )
    if not lines:
        lines.append("- Sol 尚無可用的群內結果，擴標順序待本批有標註後再定。")

    priority = metrics["distillation_priority"]
    if priority:
        cluster = clusters[priority]
        paired = cluster["paired_reviews"]
        differences = f"{paired['any_disagreements']}/{paired['pairs']}"
        example = paired["differences"][0]
        if paired["material_disagreements"]:
            purpose = "優先保留為蒸餾難例並複核標籤"
        else:
            purpose = "優先檢查分數刻度的小幅差異"
        lines.append(
            f"- {purpose}。{name(cluster)} 同窗的 Sol 與 Astra 有 {differences} 組分歧，"
            f"其中 {paired['rally_flips']} 組回合判定翻轉、"
            f"{paired['highlight_flips']} 組跨過精華門檻。"
            f"其中一窗的 Sol 為 {example['sol_score']:g} 分、"
            f"Astra 為 {example['astra_score']:g} 分。"
            "覆核樣本經篩選，這個比例適合挑難例。"
        )
    elif any(cluster["paired_reviews"]["pairs"] for cluster in clusters.values()):
        total = sum(cluster["paired_reviews"]["pairs"] for cluster in clusters.values())
        lines.append(f"- 已配對的 {total} 個候選窗在回合判定與評分一致，暫無分歧群可優先蒸餾。")
    else:
        lines.append("- 目前沒有可配對的 Sol/Astra 標註，尚無同窗分歧可比較。")
    return lines


def _case_table(examples: dict, waves: dict) -> list:
    lines = [
        "| 判定 | 波次 | 原片 | 視窗及中心（秒） | 聲峰/秒 | 本地分數 | 模型/精華分 | 可觀察依據 |",
        "|---|---|---|---|---:|---:|---|---|",
    ]

    def decimal(value) -> str:
        return f"{value:.3f}" if _number(value) else "缺值"

    for name, title in CASE_TITLES.items():
        rows = examples[name]
        if not rows:
            lines.append(f"| {title} | | | | | | | 本批無符合例 |")
        for row in rows:
            window = row["timestamps"]
            span = f"{window['start']:.3f} 至 {window['end']:.3f}"
            if _number(point := row["point_sec"]):
                span += f"（中心 {point:.3f}）"
            wave = waves.get(row["wave_id"], "")
            tier = "Astra" if row["model_tier"] == ASTRA else "Sol"
            preview = f"[{title}]({row['preview']})" if row.get("preview") else title
            lines.append(
                f"| {preview} | {wave} | {_cell(row['video_name'])} | {span} | "
                f"{decimal(row['audio_peaks_per_sec'])} | {decimal(row['local_score'])} | "
                f"{tier}/{row['highlight_score']:g} | "
                f"{_cell(row['reason'] or '未提供可觀察摘要')} |"
            )
    return lines


def _money(value) -> str:
    return f"US${value:,.6f}"


def _markdown(metrics: dict, manifest: dict) -> str:
    usage = metrics["usage"]
    controls = metrics["controls"]
    clusters = metrics["candidate_clusters"]
    waves = metrics["waves"]
    reel = manifest["reel"]
    cuts = manifest["cuts"]
    lines = [
        "# 桌球候選分群分析",
        "",
        f"本批涵蓋 {len(metrics['sources'])} 支原片，"
        f"完成 {metrics['labeled_windows']} 個不同視窗。",
        f"Sol 完成 {metrics['sol_rows']} 筆，Astra 完成 {metrics['astra_rows']} 筆。",
    ]
    if waves:
        lines.append("波次 " + "、".join(waves.values()) + "。群組以各波次的候選池計算。")
    coverage = metrics["source_coverage"]
    if coverage.get("source_seconds"):
        lines.append(
            f"原片共 {coverage['source_seconds']:,.2f} 秒，"
            f"候選聯集覆蓋 {coverage['candidate_seconds']:,.2f} 秒，"
            f"非候選時區 {coverage['excluded_seconds']:,.2f} 秒。"
        )
    for proof in metrics.get("local_quality", []):
        lines.append(
            f"波次 {proof['wave'][:6]} 的 {proof['windows']} 個視窗共抽得 "
            f"{proof['jpeg_frames']:,} 張 512 x 512 JPEG，幀數不足的視窗有 "
            f"{proof['frame_shortfall_count']} 個。"
        )
        if proof["silhouette"] is not None:
            lines.append(
                f"DGX Spark 在 {proof['evaluated']} 個候選算得輪廓係數 "
                f"{proof['silhouette']:.3f}。這個值描述五項聲畫特徵的群間分離程度。"
            )
    if usage.get("budget_stop"):
        lines.append("本批有預算停止紀錄，以下結果使用已成功回傳的標註。")
    if not metrics["labeled_windows"]:
        lines.append("目前沒有成功標註，可查看抽樣與帳務，比例仍待資料。")
    lines += [
        "",
        f"[分群明細與逐筆標註]({METRICS}) · [剪點與驗證紀錄]({MANIFEST})",
        "",
        "## 各群組候選表現",
        "",
        "主表使用全部已完成的 Sol 標註，讓群組採用相同模型。回合率分母為已標註視窗，"
        "精華率計入判為回合且分數至少 7.5 分的視窗，分母相同。",
        "",
        *_cluster_table(clusters, waves),
        "",
        "### Astra 覆核後",
        "",
        "每個視窗優先採用 Astra，只有 Sol 時採用 Sol。由於覆核集中在被選中的視窗，"
        "各群配比可能不同。",
        "",
        *_cluster_table(clusters, waves, final=True),
        "",
        "## 非候選控制窗",
        "",
        "中心漏網率以有明確中心判定的控制窗為分母，計算中心時點實際落在回合內的比例。"
        "整窗精華率以完成審查的全部控制窗為分母，計算窗內判為回合且達 7.5 分的比例。"
        "兩個指標所用的時點與分母各有定義，前者也受非候選時區的抽樣設計限制。",
        "",
        "| 判定層 | 控制池 | 計畫抽樣 | 已標註 | 中心漏網率 | 中心未知 | 整窗回合率 | 整窗精華率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for title, row in (("Sol", controls), ("覆核後", controls["final"])):
        lines.append(
            f"| {title} | {row['pool']} | {row['planned_sample']} | {row['reviewed']} | "
            f"{_rate_text(row['target_rally'])} | {row['unknown_target']} | "
            f"{_rate_text(row['rally'])} | {_rate_text(row['window_highlight'])} |"
        )
    lines += ["", "## 抽樣限制與後續擴標", "", *_decision_notes(metrics), ""]
    sampling = metrics["sampling"]
    if sampling.get("candidate_sample_method") == (
        "simple random sampling without replacement within each cluster"
    ):
        lines.append(
            "- 群內候選採不重複的簡單隨機抽樣，控制中心按非候選區間的時長抽取。"
            "控制窗外緣可能延伸到候選時區，中心與整窗依各自定義計算。"
        )
    lines += [
        "- 表中的比例區間使用 95% Wilson 二項區間，反映已判定樣本的計數不確定性。"
        "同片相鄰視窗可能重複涵蓋同一回合，預算中斷也會改變已完成樣本的代表性。"
        "套用到新場次前宜補跨來源樣本，並用人工標註核對模型判定。",
        "- 擴標時涵蓋尚缺的原片或局部特徵分位，並記錄納入機率，方便回估群內比例。",
        "- 將控制窗中心命中的回合回查到發球與死球，記錄候選漏掉或截斷的原因。"
        "同時保留中心判定不清的窗，交由人工或高密度影格覆核。",
        "- 擴標保留同群中的一般回合和高分回合，並以原片或場次切分後續評估資料。"
        "精華偏好與剪點需再由人工複核。",
        "",
        "## 本批標註逐例對照",
        "",
        "取本批落盤的模型標註。高分例取自合輯剪點，遭退例以本地分數較高者優先，"
        "控制例依中心判定取較有信心者。這些例子供回看畫面，待人工複核。",
        "",
        *_case_table(metrics["case_examples"], waves),
        "",
        "## Top 10 精華",
        "",
        f"排名限於本批已審樣本，最終判為回合共 {manifest['rated_rallies']} 個視窗。"
        "同一視窗採用 Astra 優先，按分數、同分的覆核層級與信心排序，"
        "同片剪點重疊時保留排名較前的一段。",
    ]
    if reel["status"] == "ready":
        above = sum(cut["highlight_score"] >= HIGHLIGHT_THRESHOLD for cut in cuts)
        lines.append(
            f"實際合輯 {len(cuts)} 段，{reel['duration_sec']:.2f} 秒，720p 原速。"
            f"其中 {above} 段達到 {HIGHLIGHT_THRESHOLD:g} 分。"
            f"有音源的片段保留現場音，其餘片段使用靜音軌。[播放精華合輯]({VIDEO})"
        )
    elif reel["status"] == "failed":
        lines.append(f"本批已列出 {len(cuts)} 組剪點，合輯渲染或驗證尚未通過。")
        lines.append(f"失敗原因見[剪點與驗證紀錄]({MANIFEST})。")
    else:
        lines.append("目前沒有可裁切的回合，本批合輯尚未產生。")
    if reel.get("previous_video_retained"):
        lines.append("目標位置保留先前的影片，本批剪點紀錄未引用該檔。")
    if cuts:
        lines += [
            "",
            "| 排名 | 原片 | 視窗來源 | 分數 | 模型 | 原片剪點（秒） "
            "| 剪點依據 | 球型、標籤 | 動作摘要 |",
            "|---:|---|---|---:|---|---:|---|---|---|",
        ]
        for cut in cuts:
            basis = "模型精確剪點" if cut["cut_basis"] == "model_boundaries" else "整窗預覽"
            kind = "控制" if cut["kind"] == "control" else "候選"
            tags = "、".join(filter(None, [cut["rally_type"], *cut["tags"]])) or "未定"
            lines.append(
                f"| {cut['rank']} | {_cell(cut['video_name'])} | {kind} | "
                f"{cut['highlight_score']:g} | {cut['model_tier']} | "
                f"{cut['render_start_sec']:.6f} 至 {cut['render_end_sec']:.6f} | "
                f"{basis} | {_cell(tags)} | {_cell(cut['action'] or '動作摘要缺失')} |"
            )
    lines += [
        "",
        "## 模型用量與批次餘額",
        "",
        "| 模型 | 呼叫 | 輸入 token | 輸出 token | 已結算 |",
        "|---|---:|---:|---:|---:|",
    ]
    by_model = usage["by_model"]
    for tier in dict.fromkeys([SOL, ASTRA, *by_model]):
        row = by_model.get(tier, {})
        lines.append(
            f"| {_cell(tier)} | {row.get('calls', 0):,} | "
            f"{row.get('input_tokens', 0):,} | {row.get('output_tokens', 0):,} | "
            f"{_money(row.get('cost_usd', 0))} |"
        )
    totals = {
        field: sum(row.get(field, 0) for row in by_model.values())
        for field in ("calls", "input_tokens", "output_tokens")
    }
    lines += [
        f"| **總計** | {totals['calls']:,} | {totals['input_tokens']:,} | "
        f"{totals['output_tokens']:,} | {_money(usage['spent_usd'])} |",
        "",
        f"批次上限 {_money(usage['cap_usd'])}，已結算 {_money(usage['spent_usd'])}，"
        f"未結預留 {_money(usage['held_usd'])}，"
        f"扣除預留後可用餘額 {_money(usage['remaining_usd'])}。",
    ]
    return "\n".join(lines) + "\n"


def publish(plan: dict, dataset: Path, usage: dict, reports: Path, work: Path) -> dict:
    """Publish a report and verified reel exclusively from plan and settled labels."""
    reports.mkdir(parents=True, exist_ok=True)
    items = {item["chunk_id"]: item for item in plan["items"]}
    if len(items) != len(plan["items"]):
        raise ValueError("Duplicate chunk IDs in the plan")
    sources = {source["video_id"]: source for source in plan["sources"]}
    if len(sources) != len(plan["sources"]):
        raise ValueError("Duplicate original video IDs in the plan")
    for item in items.values():
        if item["video_id"] not in sources or item["kind"] not in ("candidate", "control"):
            raise ValueError(f"Unknown original video or sample kind: {item['chunk_id']}")
    labels, dataset_sha256 = _load_rows(dataset, items)
    metrics = _metrics(plan, items, labels, usage, dataset_sha256)
    cuts, skipped, rated_rallies = _select_cuts(items, labels)
    metrics["case_examples"] = _case_examples(items, labels, cuts)
    preview_dir = reports / "cluster_examples"
    preview_dir.mkdir(exist_ok=True)
    source_info = {}
    for group in metrics["case_examples"].values():
        for row in group:
            item = items[row["chunk_id"]]
            source = item["video_id"]
            if source not in source_info:
                source_info[source] = _source_info(sources[source], item)
            cut = dict(
                item,
                render_start_sec=item["timestamps"]["start"],
                render_end_sec=item["timestamps"]["end"],
            )
            clip, evidence = _render_clip(cut, source_info[source], preview_dir)
            row["preview"] = str(clip.relative_to(reports))
            row["preview_sha256"] = evidence["sha256"]

    reel = {"status": "no_eligible_results"}
    if cuts:
        try:
            reel = _render(cuts, sources, reports, work)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            reel = {"status": "failed", "error": str(error)}
    if reel["status"] != "ready":
        reel["previous_video_retained"] = (reports / VIDEO).is_file()

    manifest = {
        "schema_version": 1,
        "dataset_sha256": dataset_sha256,
        "render_format": RENDER_FORMAT,
        "rank_scope": "reviewed_windows_only",
        "rank_limit": LIMIT,
        "rated_rallies": rated_rallies,
        "cuts": cuts,
        "skipped": skipped,
        "reel": reel,
    }
    _save(reports / METRICS, metrics)
    _save(reports / MANIFEST, manifest)
    _write(reports / REPORT, _markdown(metrics, manifest))
    return {
        "report": str(reports / REPORT),
        "metrics": str(reports / METRICS),
        "manifest": str(reports / MANIFEST),
        "video": str(reports / VIDEO) if reel["status"] == "ready" else None,
        "labeled_windows": metrics["labeled_windows"],
        "ranked_windows": len(cuts),
        "render": reel,
    }
