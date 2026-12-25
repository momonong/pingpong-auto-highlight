from __future__ import annotations

import json
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pingpong_highlight.config import Settings
from pingpong_highlight.pipeline import scene_pose, scene_ranker, scene_runtime, scene_v55_ranker
from pingpong_highlight.pipeline.audio import analyze_audio
from pingpong_highlight.pipeline.detect import DetectionConfig, detect_points
from pingpong_highlight.pipeline.markers import MarkerLookup, recording_offsets
from pingpong_highlight.pipeline.media import (
    MediaError,
    SceneInputUnavailable,
    build_point_reel,
    export_clip,
    probe_media,
)
from pingpong_highlight.pipeline.motion import analyze_motion

ProgressCallback = Callable[[float, str], None]


class HighlightProcessor:
    def __init__(self, settings: Settings, *, marker_lookup: MarkerLookup | None = None):
        self.settings = settings
        self.marker_lookup = marker_lookup

    def run(
        self,
        source: Path,
        output_dir: Path,
        progress: ProgressCallback | None = None,
        *,
        source_name: str | None = None,
        review_first: bool = False,
    ) -> dict[str, Any]:
        report = progress or (lambda _value, _stage: None)
        output_dir.mkdir(parents=True, exist_ok=True)
        source_name = source_name or source.name

        report(0.01, "probing")
        media = probe_media(source)
        report(0.04, "audio-analysis")
        audio = analyze_audio(
            source,
            media,
            sample_rate=self.settings.audio_sample_rate,
            progress=lambda value: report(0.04 + value * 0.30, "audio-analysis"),
        )
        report(0.35, "motion-analysis")
        motion = analyze_motion(
            source,
            media,
            fps=self.settings.video_sample_fps,
            frame_size=self.settings.analysis_frame_size,
            progress=lambda value: report(0.35 + value * 0.38, "motion-analysis"),
        )

        report(0.75, "detecting-points")
        warnings: list[str] = []
        scene_weights = scene_runtime.model_path(self.settings.data_dir)
        scene_result = None

        def scene_candidates(candidates):
            nonlocal scene_result
            if scene_weights.name == scene_runtime.V55_MODEL_PATH.name:
                try:
                    scene_result = scene_runtime.rank_v55(
                        source, media, candidates, scene_weights, self.settings.data_dir
                    )
                except SceneInputUnavailable as exc:
                    warnings.append(f"V5.5 缺少原片觀測，已使用音訊與動態候選。{exc}")
                    return candidates
                return scene_result.candidates
            try:
                model = scene_ranker.load(scene_weights)
                if "pose_weights" in model:
                    model["pose_weights"] = self.settings.data_dir / "models" / scene_pose.FILENAME
                scene_result = scene_runtime.rank(source, media, candidates, model)
            except (
                MediaError,
                ValueError,
                KeyError,
                ImportError,
                OSError,
                subprocess.SubprocessError,
            ) as exc:
                warnings.append(f"V5 場景辨識未啟用。{exc}")
                return candidates
            return scene_result.candidates

        offsets, clock_conflict = recording_offsets(source_name, media, self.marker_lookup)
        detection = detect_points(
            media.duration,
            audio,
            motion,
            DetectionConfig(
                minimum_point_score_ratio=self.settings.minimum_point_score_ratio,
                max_points=self.settings.max_points,
                target_reel_duration=self.settings.reel_target_seconds,
                pre_roll=self.settings.clip_pre_roll_seconds,
                post_roll=self.settings.clip_post_roll_seconds,
            ),
            rank_candidates=scene_candidates if scene_weights is not None else None,
            marker_offsets=offsets,
        )
        scene_used = scene_result is not None
        cascade_version = {
            scene_ranker.FALLBACK_MODEL_VERSION: "v5.1",
            scene_v55_ranker.MODEL_VERSION: "v5.5",
        }.get(scene_result.model if scene_used else None, "v5")
        points = [] if review_first else detection.points
        counted_decisions = Counter(candidate.selection for candidate in detection.candidates)
        selection_counts = {
            decision: counted_decisions[decision]
            for decision in (
                "selected",
                "below-score-threshold",
                "duration-budget",
                "point-cap",
            )
        }
        if scene_used:
            selection_counts["scene-filtered"] = counted_decisions["scene-filtered"]

        files: list[dict[str, str]] = []
        clip_paths: list[Path] = []
        for index, point in enumerate(points, start=1):
            report(
                0.78 + 0.16 * ((index - 1) / max(1, len(points))),
                f"exporting-point-{index}",
            )
            filename = f"point_{index:03d}_rank_{point.rank:02d}.mp4"
            clip_path = output_dir / filename
            export_clip(source, clip_path, point.start, point.end)
            clip_paths.append(clip_path)
            files.append({"name": filename, "kind": "point"})

        reel_duration: float | None = None
        reel_media = None
        if clip_paths:
            report(0.95, "editing-point-reel")
            reel_path = output_dir / "best_points_reel.mp4"
            try:
                build_point_reel(clip_paths, reel_path)
            except MediaError as exc:
                warnings.append(str(exc))
            else:
                files.insert(0, {"name": reel_path.name, "kind": "reel"})
                reel_media = probe_media(reel_path)
                reel_duration = reel_media.duration

        result: dict[str, Any] = {
            "algorithm_version": f"point-reel-{cascade_version}-scene-cascade"
            if scene_used
            else "point-reel-v5",
            "source_name": source_name,
            "media": media.to_dict() | {"path": source_name},
            "summary": {
                "point_count": len(points),
                "candidate_point_count": len(detection.candidates),
                "eligible_candidate_count": (
                    len(detection.candidates)
                    - selection_counts["below-score-threshold"]
                    - counted_decisions["scene-filtered"]
                ),
                "impact_count": len(audio.events),
                "motion_sample_count": int(motion.scores.size),
                "reel_duration": round(reel_duration, 3) if reel_duration is not None else None,
                "used_motion_only_fallback": any(
                    candidate.impact_count == 0 for candidate in detection.candidates
                ),
            },
            "selection": {
                "policy": f"{cascade_version}-match-then-relative-score"
                if scene_used
                else "relative-score-threshold",
                "minimum_point_score_ratio": self.settings.minimum_point_score_ratio,
                "effective_score_threshold": detection.effective_score_threshold,
                "maximum_reel_seconds": self.settings.reel_target_seconds,
                "maximum_points": self.settings.max_points,
                "decision_counts": selection_counts,
            },
            "editing": {
                "unit": "scored-point",
                "layout": "source-aspect",
                "width": reel_media.width if reel_media is not None else media.width,
                "height": reel_media.height if reel_media is not None else media.height,
                "fps": round(reel_media.fps, 3) if reel_media is not None else round(media.fps, 3),
                "transition": "hard-cut",
                "transition_seconds": 0.0,
                "clip_pre_roll_seconds": self.settings.clip_pre_roll_seconds,
                "clip_post_roll_seconds": self.settings.clip_post_roll_seconds,
                "target_reel_seconds": self.settings.reel_target_seconds,
                "final_point_fades_out": False,
            },
            "candidates": [candidate.to_dict() for candidate in detection.candidates],
            "points": [point.to_dict() for point in points],
            "warnings": warnings,
            "files": [*files, {"name": "analysis.json", "kind": "analysis"}],
        }
        if review_first:
            result["suggested_points"] = [p.to_dict() for p in detection.points]
            result["review_first"] = True
        if clock_conflict:
            result["garmin"] = {"clock_conflict": True, "markers": []}
            warnings.append("無法核對原始錄影時間，這次未套用手錶標記。")
        elif detection.marker_results:
            result["garmin"] = {"clock_conflict": False, "markers": detection.marker_results}
            result["selection"]["marker_priority"] = "unique-manual-lap"
        if scene_used:
            result["scene_model"] = scene_result.evidence()
        analysis_path = output_dir / "analysis.json"
        analysis_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report(1.0, "completed")
        return result
