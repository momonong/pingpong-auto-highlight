#!/usr/bin/env python3
"""Publish verified V3 clips to one existing workspace account. Runs on the editing host."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def publish_media(reports: Path, directory: Path, source_name: str, expected: str) -> str:
    source = (reports / source_name).resolve()
    if not source.is_relative_to(reports) or source.suffix.lower() != ".mp4":
        raise ValueError("Preview must be an MP4 inside the report directory")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Missing media digest")
    target = directory / (expected + ".mp4")
    if target.exists():
        if target.is_symlink() or digest(target) != expected:
            raise ValueError("Previously published media failed verification")
        return expected
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "preview.mp4"
        shutil.copyfile(source, staged)
        if digest(staged) != expected:
            raise ValueError("Rendered preview does not match its receipt")
        staged.chmod(0o600)
        os.replace(staged, target)
    return expected


def publish(reports: Path, completion: Path, workspace: Path, username: str) -> dict:
    reports = reports.resolve(strict=True)
    workspace = workspace.resolve(strict=True)
    database_uri = (workspace / "state.sqlite3").as_uri() + "?mode=ro"
    with sqlite3.connect(database_uri, uri=True) as db:
        owner = db.execute(
            "SELECT id FROM users WHERE username = ? AND active = 1", (username.strip().casefold(),)
        ).fetchone()
    if owner is None:
        raise ValueError("An existing active workspace account is required")
    result = read_json(completion)
    manifest = read_json(reports / "highlights_reel_v3_manifest.json")
    metrics = read_json(reports / "full_corpus_cluster_metrics.json")
    reel = manifest["reel"]
    if (
        result["phase"] != "finished"
        or result["gaps"]
        or not (result["dataset_sha256"] == metrics["dataset_sha256"] == manifest["dataset_sha256"])
        or result["report"]["reel"]["sha256"] != reel["sha256"]
        or metrics["usage"] != result["usage"]
        or reel["status"] != "ready"
        or reel["playback_speed"] != 1
    ):
        raise ValueError("Reports and completed experiment receipts do not match")

    directory = workspace / "experiment-review"
    media = directory / "media"
    directory.mkdir(mode=0o700, exist_ok=True)
    media.mkdir(mode=0o700, exist_ok=True)
    reel_key = publish_media(reports, media, reel["file"], reel["sha256"])
    chapters = []
    for cut, entry in zip(manifest["cuts"], reel["timeline"], strict=True):
        if cut["chunk_id"] != entry["chunk_id"]:
            raise ValueError("Reel chapters disagree with the rendering receipt")
        start = entry["reel_start_sec"]
        chapters.append(
            dict(
                rank=cut["rank"],
                start=start,
                end=start + entry["actual_duration_sec"],
                title=cut.get("rally_type") or "對打回合",
                score=cut["highlight_score"],
                reason=cut["reason"],
                source=cut["video_name"],
                source_start=cut["render_start_sec"],
                source_end=cut["render_end_sec"],
            )
        )
    groups = {
        **manifest["spot_checks"],
        "filtered": manifest.get("filter_cases", []),
        "v2_high_reference": manifest.get("historical_high_references", []),
    }
    clips = []
    for group, cases in groups.items():
        for number, case in enumerate(cases, 1):
            historical = group == "v2_high_reference"
            sha = case["preview_sha256"] if historical else case["media"]["sha256"]
            key = publish_media(reports, media, case["preview"], sha)
            if historical:
                reason = f"前輪 Astra 評為 {case['highlight_score']:g} 分。"
                match = case.get("v3_match")
                if match:
                    scores = "、".join(
                        f"{tier.rsplit('-', 1)[-1].title()} {score:g} 分"
                        for tier, score in match["scores"].items()
                    )
                    reason += f"與本輪最接近的候選窗重合 {match['iou']:.0%}。"
                    reason += scores or "本輪該窗未送審。"
                else:
                    reason += "本輪候選窗與這段舊剪點沒有交集。"
            else:
                reason = case["reason"] or case["selection_reason"]
            clips.append(
                dict(
                    id=f"{group}-{number:02d}",
                    group=group,
                    title=case.get("rally_type") or ("前輪高分回合" if historical else "抽檢片段"),
                    source=case["video_name"],
                    start=case["render_start_sec"],
                    end=case["render_end_sec"],
                    score=case["highlight_score"],
                    reason=reason,
                    media=key,
                    point_sec=case.get("point_sec"),
                    sol_score=case.get("sol_score"),
                    astra_score=case.get("astra_score"),
                )
            )
    group = metrics["candidate_groups"][0]
    blind = metrics["blind"]["gpt-6.2-sol"]
    split = result["split"]["files"]
    catalog = dict(
        owner_id=owner[0],
        title="桌球精華實驗 V3",
        summary=dict(
            videos=result["sources"],
            candidates=group["estimate"]["population"],
            reviewed_candidates=group["final"]["reviewed"],
            blind_points=blind["overall"]["planned"],
            outside_points=blind["outside"]["planned"],
            misses=blind["outside"]["miss"]["numerator"],
            outside_classified=blind["outside"]["center_classified"],
            spend_usd=result["usage"]["spent_usd"],
            train=split["train"]["rows"],
            val=split["val"]["rows"],
            high_count=len(groups["high"]),
        ),
        model=dict(
            status="labels_ready",
            description="教師標註與訓練、驗證資料已準備好。這批資料的本地學生模型尚待訓練與驗證。",
        ),
        reel=dict(duration_sec=reel["duration_sec"], media=reel_key, chapters=chapters),
        clips=clips,
    )
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        staged = Path(temp) / "current.json"
        staged.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
        staged.chmod(0o600)
        os.replace(staged, directory / "current.json")
    return {"clips": len(clips), "chapters": len(chapters), "reel_sha256": reel_key}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reports", "completion", "workspace"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--owner", required=True, help="Existing workspace username")
    args = parser.parse_args()
    print(json.dumps(publish(args.reports, args.completion, args.workspace, args.owner)))
