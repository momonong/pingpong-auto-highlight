from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

import pingpong_highlight.pipeline.processor as processor_module
from pingpong_highlight.config import Settings
from pingpong_highlight.pipeline.media import probe_media
from pingpong_highlight.pipeline.models import AudioFeatures, MediaInfo, MotionFeatures
from pingpong_highlight.pipeline.processor import HighlightProcessor


def _write_impacts(path: Path, duration: float = 8.0, sample_rate: int = 16_000) -> None:
    rng = np.random.default_rng(42)
    samples = rng.normal(0, 0.0004, int(duration * sample_rate))
    for event_time in (1.2, 1.65, 2.1, 2.55, 3.0, 3.45, 3.9):
        length = int(0.018 * sample_rate)
        index = int(event_time * sample_rate)
        phase = np.arange(length) / sample_rate
        impact = 0.8 * np.sin(2 * np.pi * 3_200 * phase) * np.exp(-phase * 180)
        samples[index : index + length] += impact
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")
def test_end_to_end_signal_fusion_pipeline(tmp_path: Path, monkeypatch) -> None:
    # Exercise the audio/motion pipeline as it runs on an installation without a ranker.
    monkeypatch.setattr(processor_module.scene_runtime, "model_path", lambda _: None)
    audio = tmp_path / "impacts.wav"
    source = tmp_path / "phone.mp4"
    _write_impacts(audio)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=480x270:rate=30:duration=8",
            "-i",
            str(audio),
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )

    settings = Settings(
        data_dir=tmp_path / "data",
        upload_token="test",
        reel_target_seconds=10.0,
    )
    settings.ensure_directories()
    output = tmp_path / "output"
    result = HighlightProcessor(settings).run(source, output)

    assert result["algorithm_version"] == "point-reel-v5"
    assert result["summary"]["impact_count"] >= 5
    assert result["summary"]["point_count"] >= 1
    assert result["summary"]["candidate_point_count"] == len(result["candidates"])
    assert result["selection"]["policy"] == "relative-score-threshold"
    assert result["selection"]["minimum_point_score_ratio"] == 0.87
    assert result["selection"]["maximum_points"] is None
    assert result["selection"]["effective_score_threshold"] is not None
    assert any(candidate["selection"] == "selected" for candidate in result["candidates"])
    assert result["editing"]["unit"] == "scored-point"
    assert result["editing"]["layout"] == "source-aspect"
    assert result["editing"]["width"] == 480
    assert result["editing"]["height"] == 270
    assert result["editing"]["clip_pre_roll_seconds"] == 3.0
    assert result["editing"]["clip_post_roll_seconds"] == 2.7
    assert result["editing"]["transition"] == "hard-cut"
    assert result["editing"]["transition_seconds"] == 0.0
    assert result["editing"]["target_reel_seconds"] == 10.0
    assert result["editing"]["final_point_fades_out"] is False
    assert json.loads((output / "analysis.json").read_text(encoding="utf-8")) == result
    points = result["points"]
    assert points[0]["clip_start"] == 0
    assert points[0]["pre_context_seconds"] == points[0]["rally_start"]
    assert points[-1]["post_context_seconds"] == 2.7

    point_files = [record for record in result["files"] if record["kind"] == "point"]
    assert len(point_files) == len(points)
    expected_durations = {
        record["name"]: point["duration"] for record, point in zip(point_files, points, strict=True)
    }
    expected_durations["best_points_reel.mp4"] = sum(point["duration"] for point in points)
    for filename, duration in expected_durations.items():
        clip = output / filename
        clip_media = probe_media(clip)
        assert clip_media.has_audio
        assert clip_media.duration == pytest.approx(duration, abs=2 / clip_media.fps)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(clip), "-f", "null", "-"],
            check=True,
        )


def test_pipeline_completes_with_analysis_when_no_candidates_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "quiet.mp4"
    source.touch()
    media = MediaInfo(
        path=source,
        duration=10.0,
        width=1920,
        height=1080,
        fps=30.0,
        video_codec="h264",
        has_audio=True,
        audio_codec="aac",
    )
    monkeypatch.setattr(processor_module, "probe_media", lambda _path: media)
    monkeypatch.setattr(
        processor_module,
        "analyze_audio",
        lambda *_args, **_kwargs: AudioFeatures.empty(),
    )
    monkeypatch.setattr(
        processor_module,
        "analyze_motion",
        lambda *_args, **_kwargs: MotionFeatures.empty(),
    )

    output = tmp_path / "output"
    result = HighlightProcessor(
        Settings(data_dir=tmp_path / "data", upload_token="test")
    ).run(source, output)

    assert result["summary"]["point_count"] == 0
    assert result["summary"]["candidate_point_count"] == 0
    assert result["summary"]["reel_duration"] is None
    assert result["selection"]["effective_score_threshold"] is None
    assert result["selection"]["decision_counts"] == {
        "selected": 0,
        "below-score-threshold": 0,
        "duration-budget": 0,
        "point-cap": 0,
    }
    assert result["files"] == [{"name": "analysis.json", "kind": "analysis"}]
    assert not (output / "best_points_reel.mp4").exists()
    assert (output / "analysis.json").is_file()
