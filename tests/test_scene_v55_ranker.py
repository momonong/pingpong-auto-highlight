"""Contracts for portable V5.5 inference and its two legacy camera paths."""

import numpy as np
import pytest

from pingpong_highlight.pipeline import (
    scene_cadence,
    scene_features,
    scene_global,
    scene_pose,
    scene_ranker,
    scene_runtime,
)
from pingpong_highlight.pipeline.media import MediaError, SceneInputUnavailable
from pingpong_highlight.pipeline.models import MediaInfo


def test_release_rejects_substituted_weights_before_inference(tmp_path):
    source = tmp_path / "clip.mp4"
    media = MediaInfo(source, 46, 1920, 1080, 30, "hevc", True)
    substituted = tmp_path / scene_runtime.V55_MODEL_PATH.name
    substituted.write_bytes(b"not the frozen weights")

    with pytest.raises(MediaError, match="SHA-256") as error:
        scene_runtime.rank_v55(source, media, [], substituted, tmp_path)
    assert not isinstance(error.value, SceneInputUnavailable)


def test_missing_audio_reports_an_unavailable_scene_input(tmp_path):
    source = tmp_path / "silent.mp4"
    media = MediaInfo(source, 46, 1920, 1080, 30, "hevc", False)
    with pytest.raises(SceneInputUnavailable, match="音軌"):
        scene_runtime.rank_v55(source, media, [], tmp_path / "weights.npz", tmp_path)


@pytest.mark.parametrize(
    "cause", ["ffmpeg_cuda_out_of_memory", "torch_cuda_out_of_memory", "decode"]
)
def test_v55_retries_capacity_errors_on_cpu_and_preserves_decode_errors(
    tmp_path, monkeypatch, cause
):
    import torch

    from pingpong_highlight.pipeline import scene_v55_features

    devices = []

    def extract(*args, use_cuda, **kwargs):
        devices.append(use_cuda)
        if use_cuda:
            if cause == "torch_cuda_out_of_memory":
                raise torch.cuda.OutOfMemoryError()
            raise MediaError(
                "CUDA_ERROR_OUT_OF_MEMORY" if cause.startswith("ffmpeg") else "bad frame"
            )
        return "measured"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(scene_v55_features, "extract", extract)
    if cause == "decode":
        with pytest.raises(MediaError, match="bad frame"):
            scene_runtime._measure_v55(tmp_path / "clip.mp4", None, [], tmp_path)
        assert devices == [True]
    else:
        measured, reason = scene_runtime._measure_v55(tmp_path / "clip.mp4", None, [], tmp_path)
        assert (measured, reason) == ("measured", cause)
        assert devices == [True, False]


def _linear_head(width, logits):
    return {
        "center": np.zeros(width, dtype=np.float32),
        "scale": np.ones(width, dtype=np.float32),
        "W0": np.zeros((len(logits), width), dtype=np.float32),
        "b0": np.array(logits, dtype=np.float32),
    }


@pytest.fixture
def v55_checkpoint(tmp_path):
    names = (
        *(f"v53_feature_{i}" for i in range(26)),
        "pixel_bilateral_halfsecond_peak",
        "pixel_outside_vs_main",
        "pixel_opposite_side_peak_rate",
        *(f"other_feature_{i}" for i in range(84)),
    )
    projective_width = len(scene_features.FEATURES)
    global_width = len(scene_global.STANCE_FEATURES)
    cadence_width = scene_cadence.DIMENSION
    base = scene_ranker.artifact_fields(
        {
            "scene": _linear_head(projective_width + scene_pose.DIMENSION, [3, 0, 0]),
            "rank": _linear_head(projective_width, [0]),
            "cadence": _linear_head(cadence_width, [3, 0, 0]),
            "cadence_cutoff": 0.1,
            "threshold": 0.7,
            "margin": 0.0,
        }
    ) | scene_ranker.fallback_fields(
        {
            "scene": _linear_head(global_width, [3, 0, 0]),
            "rank": _linear_head(global_width, [0]),
            "cadence": _linear_head(cadence_width, [3, 0, 0]),
            "practice": _linear_head(global_width + cadence_width, [3, 0]),
            "threshold": 0.7,
            "margin": 0.0,
            "cadence_cutoff": 0.1,
            "cadence_policy": scene_ranker.PRACTICE_POLICY,
            "practice_threshold": 0.72,
            "minimum_point_quality": 2.5,
        }
    )
    z = np.zeros
    residual = {
        "columns": np.array([0]),
        "center": z(1, np.float32),
        "scale": np.ones(1, np.float32),
        "residual_encode_weight": z((1, 1), np.float32),
        "residual_encode_bias": z(1, np.float32),
        "residual_auxiliary_weight": z((5, 1), np.float32),
        "residual_auxiliary_bias": z(5, np.float32),
        "residual_scene_weight": z((2, 6), np.float32),
        "residual_scene_bias": z(2, np.float32),
        "residual_skip_weight": z((2, 1), np.float32),
        "residual_rank_weight": z((1, 1), np.float32),
        "residual_rank_bias": z(1, np.float32),
    }
    policy = {
        "variant": "test",
        "keep": 0.0,
        "rescue": 1.01,
        "drill_veto": 0.63,
        "rank_weight": 1.0,
        "rank_penalty": 0.0,
        "high_quality_minimum": 5.0,
        "active_drill_ceiling": 0.51,
        "main_peak_floor": 1.0,
        "background_ceiling": 0.5,
        "alternating_rate_floor": 0.1,
    }
    path = tmp_path / "scene_v55.npz"
    np.savez(
        path,
        model_version="v5.5-semantic-residual-scene-ranker-1",
        input_schema="tt-v55-window-semantics-1",
        feature_names=names,
        classes=scene_ranker.CLASSES,
        **{f"final/base/{name}": value for name, value in base.items()},
        **{f"final/residual/{name}": value for name, value in residual.items()},
        **{f"final/policy/{name}": value for name, value in policy.items()},
        **{
            "final/base/side__center": z(26, np.float32),
            "final/base/side__spread": np.ones(26, np.float32),
            "final/base/side__rank_0_weight": z((1, 26), np.float32),
            "final/base/side__rank_0_bias": z(1, np.float32),
            "final/base/side__rank_2_weight": z((1, 1), np.float32),
            "final/base/side__rank_2_bias": z(1, np.float32),
            # Public inference must not load this invalid test-only head.
            "evaluation/held/policy/keep": np.asarray(dict(forbidden=True)),
        },
    )
    return path, names


def test_final_ranker_preserves_camera_gate_rescue_and_confidence(v55_checkpoint):
    from pingpong_highlight.pipeline import scene_v55_ranker

    path, names = v55_checkpoint
    model = scene_v55_ranker.load(path)
    features = np.zeros((4, len(names)), dtype=np.float32)
    features[2, 26:29] = 1.1, 0.4, 0.2
    cadence = np.zeros(scene_cadence.DIMENSION, dtype=np.float32)
    rectified = {
        "projective": np.zeros(len(scene_features.FEATURES), dtype=np.float32),
        "pose": np.zeros(scene_pose.DIMENSION, dtype=np.float32),
        "cadence": cadence,
    }
    global_ = {
        "global": np.zeros(len(scene_global.STANCE_FEATURES), dtype=np.float32),
        "cadence": cadence,
        "regularity": np.inf,
    }
    legacy = [
        rectified | {"regularity": 0.0},
        rectified | {"regularity": np.inf},
        rectified | {"regularity": 0.0},
        global_,
    ]
    routes = ["table-rectified"] * 3 + ["global-unrectified"]
    result = scene_v55_ranker.predict(model, features, names, features[:, :26], legacy, routes)

    assert [r["admitted"] for r in result] == [False, True, True, True]
    assert [r["score"] for r in result] == [0.0, 5.125, 5.125, 5.125]
    assert [r["scene"] for r in result] == ["idle", *(["match_play"] * 3)]
    assert [r["scene_confidence"] for r in result] == [0.5, 0.25, 0.25, 0.25]
    assert [r["high_quality_rescue"] for r in result] == [False, False, True, False]
    assert [r["backbone_cadence_filtered"] for r in result] == [True, False, True, False]
    assert [r["route"] for r in result] == routes

    with pytest.raises(ValueError, match="route"):
        scene_v55_ranker.predict(model, features, names, None, legacy, "global-unrectified")
    bad_core = np.ones((4, 26), dtype=np.float32)
    with pytest.raises(ValueError, match="temporal"):
        scene_v55_ranker.predict(model, features, names, bad_core, legacy, routes)
