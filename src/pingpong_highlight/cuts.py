"""Candidate-first editing. Source clocks are integer milliseconds throughout the UI."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Literal

import anyio
from pydantic import BaseModel, ConfigDict, Field

from pingpong_highlight.config import DEFAULT_CLIP_POST_ROLL_SECONDS, DEFAULT_CLIP_PRE_ROLL_SECONDS
from pingpong_highlight.db import CutChange, JobRecord, StateConflict
from pingpong_highlight.pipeline.media import build_selected_reel, export_clip, probe_media

MIN_MS = 300
MAX_MS = 90_000
Sheet = dict[str, Any]


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    generation: str = Field(pattern=r"^[a-f0-9]{32}$")
    revision: int = Field(ge=0)


class Edit(Revision):
    # Omitting the ID adds an interval the detector missed.
    id: str | None = Field(default=None, max_length=40)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    decision: Literal["pending", "keep", "reject"]


def available(job: JobRecord) -> bool:
    result = job.result or {}
    duration = result.get("media", {}).get("duration")
    return bool(
        (job.status == "completed" or (job.status == "failed" and job.cut_plan))
        and isinstance(result.get("candidates"), list)
        and isinstance(duration, (float, int))
        and math.isfinite(duration)
        and duration >= 0.3
    )


def generation(job: JobRecord) -> str:
    result = job.result or {}
    # Publishing a reel changes job.updated_at and points, but not the underlying proposals.
    baseline = [
        job.upload_id,
        result.get("algorithm_version"),
        result["media"]["duration"],
        result["candidates"],
        result.get("suggested_points", result.get("points", [])),
        result.get("selection"),
        result.get("scene_model"),
        (result.get("editing") or {}).get("clip_pre_roll_seconds"),
        (result.get("editing") or {}).get("clip_post_roll_seconds"),
        result.get("garmin"),
    ]
    return hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()[:32]


def initial_sheet(job: JobRecord) -> Sheet:
    result = job.result or {}
    length = round(result["media"]["duration"] * 1000)
    editing = result.get("editing") or {}
    before = round(1000 * editing.get("clip_pre_roll_seconds", DEFAULT_CLIP_PRE_ROLL_SECONDS))
    after = round(1000 * editing.get("clip_post_roll_seconds", DEFAULT_CLIP_POST_ROLL_SECONDS))
    suggestions = {
        (round(p["rally_start"] * 1000), round(p["rally_end"] * 1000)): p
        for p in result.get("suggested_points", result.get("points", []))
        if p.get("rally_start") is not None and p.get("rally_end") is not None
    }
    laps = {
        round(m["rally_end"] * 1000)
        for m in result.get("garmin", {}).get("markers", [])
        if m.get("rally_end") is not None
    }
    rows = []
    for i, c in enumerate(result["candidates"], 1):
        a, b = (round(1000 * c[k]) for k in ("rally_start", "rally_end"))
        p = suggestions.get((a, b), {})
        start = max(0, round(1000 * p.get("clip_start", p.get("start", (a - before) / 1000))))
        end = min(length, round(1000 * p.get("clip_end", p.get("end", (b + after) / 1000))))
        if not 0 <= a < b <= length or not 0 <= start < end <= length:
            raise ValueError("Invalid candidate times")
        start = min(start, length - MIN_MS)
        end = min(max(start + MIN_MS, end), start + MAX_MS)
        rows.append(
            dict(
                id=f"c{i}",
                number=i,
                model=c,
                garmin=b in laps,
                initial_start_ms=start,
                initial_end_ms=end,
                start_ms=start,
                end_ms=end,
                decision="pending",
            )
        )
    rows.sort(key=lambda row: (row["model"]["rally_start"], row["number"]))
    return {
        "schema": "highlightcraft.cuts.v1",
        "job_id": job.id,
        "source_id": job.upload_id,
        "generation": generation(job),
        "revision": 0,
        "duration_ms": length,
        "algorithm": result.get("algorithm_version"),
        "selection": result.get("selection"),
        "scene_model": result.get("scene_model"),
        "garmin": result.get("garmin"),
        "min_ms": MIN_MS,
        "max_ms": MAX_MS,
        "clips": rows,
    }


def check_version(sheet: Sheet, version: Revision) -> None:
    if (sheet["generation"], sheet["revision"]) != (version.generation, version.revision):
        raise StateConflict("Review changed")


def apply_edit(sheet: Sheet, edit: Edit) -> CutChange:
    check_version(sheet, edit)
    a, b = edit.start_ms, edit.end_ms
    if b > sheet["duration_ms"] or not MIN_MS <= b - a <= MAX_MS:
        raise ValueError("Cut outside the recording or duration limits")
    rows = sheet["clips"]
    if edit.id is None:
        before = None
        number = len(rows) + 1
        row = dict(
            id=f"m{number}",
            number=number,
            model=None,
            garmin=False,
            initial_start_ms=a,
            initial_end_ms=b,
        )
        rows.append(row)
        rows.sort(
            key=lambda r: (
                round(r["model"]["rally_start"] * 1000) if r["model"] else r["initial_start_ms"],
                r["number"],
            )
        )
    else:
        row = next((r for r in rows if r["id"] == edit.id), None)
        if row is None:
            raise ValueError("Unknown candidate")
        before = (row["decision"], row["start_ms"], row["end_ms"])
    row.update(start_ms=a, end_ms=b, decision=edit.decision)
    return CutChange(edit.revision, row["id"], before, (edit.decision, a, b))


def picks(sheet: Sheet) -> list[dict]:
    return sorted(
        (r for r in sheet["clips"] if r["decision"] == "keep"),
        key=lambda r: (r["start_ms"], r["end_ms"], r["number"]),
    )


def render_review(job: JobRecord, source: Path, output: Path, previous: Path, report) -> dict:
    sheet = job.cut_plan
    if not sheet or sheet["generation"] != generation(job) or not picks(sheet):
        raise ValueError("Missing or stale cut plan")
    original = job.result or {}
    output.mkdir(parents=True, exist_ok=True)
    rows = picks(sheet)
    points = []
    clips = []
    files = []
    for i, row in enumerate(rows, 1):
        report(0.86 * (i - 1) / len(rows), f"exporting-point-{i}")
        start, end = row["start_ms"] / 1000, row["end_ms"] / 1000
        path = output / f"point_{i:03d}_rank_{i:02d}.mp4"
        export_clip(source, path, start, end)
        clips.append(path)
        files.append({"name": path.name, "kind": "point"})
        core = row["model"] or {}
        point = {
            "start": start,
            "end": end,
            "clip_start": start,
            "clip_end": end,
            "duration": round(end - start, 3),
            "candidate_id": row["id"],
            "rank": i,
            "reason": "manual-selection",
            "score": core.get("score"),
        }
        if core and start <= core["rally_start"] < core["rally_end"] <= end:
            point.update(
                rally_start=core["rally_start"],
                rally_end=core["rally_end"],
                pre_context_seconds=round(core["rally_start"] - start, 3),
                post_context_seconds=round(end - core["rally_end"], 3),
            )
        points.append(point)
    report(0.9, "editing-point-reel")
    reel = output / "best_points_reel.mp4"
    # Match the mobile share path. Validate every input and avoid a second encode for
    # compatible streams, including long reviews where opening all decoders is costly.
    try:
        anyio.run(build_selected_reel, clips, reel)
    finally:
        reel.with_suffix(".ffconcat").unlink(missing_ok=True)
    media = probe_media(reel)
    files.insert(0, {"name": reel.name, "kind": "reel"})
    # Keep the original automated edition available after the first manual export.
    for item in original.get("files", []):
        name = item["name"]
        if item.get("kind") == "reference":
            reference = name
        elif not original.get("review_first") and "cut_revision" not in original:
            reference = "auto_" + name
        else:
            continue
        src = previous / name
        if Path(name).name != name or src.is_symlink() or not src.is_file():
            raise ValueError("Original output unavailable")
        shutil.copy2(src, output / reference)
        files.append({"kind": "reference", "name": reference})
    result = original | {
        "suggested_points": original.get("suggested_points", original.get("points", [])),
        "points": points,
        "cut_revision": sheet["revision"],
        "cut_generation": sheet["generation"],
        "summary": original.get("summary", {})
        | {"point_count": len(points), "reel_duration": round(media.duration, 3)},
        "editing": original.get("editing", {})
        | {
            "unit": "manual-cut",
            "width": media.width,
            "height": media.height,
            "fps": round(media.fps, 3),
        },
        "files": [*files, {"kind": "analysis", "name": "analysis.json"}],
    }
    (output / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return result
