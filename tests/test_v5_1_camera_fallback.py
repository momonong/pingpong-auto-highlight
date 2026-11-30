from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import scene_global, scene_ranker, scene_runtime, scene_vision


def test_continuous_practice_and_separate_points_have_different_context_cadence():
    repeated = np.arange(0.2, 87, 0.6)
    separate = np.concatenate([start + np.array([0.3, 0.9, 1.6, 2.1]) for start in range(0, 87, 8)])

    steady = scene_global.context_cadence(repeated, 40.0, 48.0, 87.0)
    reset = scene_global.context_cadence(separate, 40.0, 48.0, 87.0)

    assert steady[0] > reset[0]
    assert steady[1] > reset[1]
    assert steady[2] < reset[2]
    assert np.isfinite(scene_global.context_cadence(np.array([]), 0.0, 6.0, 6.0)).all()


def test_camera_shape_and_detector_support_both_gate_table_projection():
    credible = np.array([[0.4, 0.4], [0.6, 0.4], [0.6, 0.56], [0.4, 0.56]])
    compressed = credible.copy()
    compressed[2:, 1] = 0.405
    assert scene_vision.assess_corners(credible, 0.65, "sample").use_geometry
    assert not scene_vision.assess_corners(credible, 0.64, "sample").use_geometry
    assert not scene_vision.assess_corners(compressed, 1.0, "sample").use_geometry
    invalid_consensus = scene_vision.assess_corners(credible, float("nan"), "sample")
    assert not invalid_consensus.use_geometry
    assert invalid_consensus.confidence == 0


def test_formal_v5_1_checkpoint_requires_three_recorded_session_gates():
    def evidence(matches, drills, target_day):
        return {
            name: np.array(value)
            for name, value in {
                "loso_folds": 5,
                "loso_match_recall": matches,
                "loso_drill_rate": drills,
                "loso_20261128_total": 24,
                "loso_20261128_accepted": target_day,
            }.items()
        }

    version = scene_ranker.FALLBACK_MODEL_VERSION
    assert scene_ranker._accepted_metrics(evidence(0.80, 0.10, 17), version)
    assert not scene_ranker._accepted_metrics(evidence(0.79, 0.10, 17), version)
    assert not scene_ranker._accepted_metrics(evidence(0.80, 0.125, 17), version)
    assert not scene_ranker._accepted_metrics(evidence(0.80, 0.10, 16), version)


def test_studio_prefers_accepted_model_asset_path_then_legacy(tmp_path: Path, monkeypatch):
    installed = tmp_path / "workspace"
    embedded = tmp_path / "wheel" / "v5_1_scene_ranker.npz"
    embedded.parent.mkdir()
    monkeypatch.setattr(scene_runtime, "PACKAGE_MODEL", embedded)
    old = installed / scene_runtime.MODEL_RELATIVE_PATH
    old.parent.mkdir(parents=True)
    old.touch()
    assert scene_runtime.model_path(installed) == old
    embedded.touch()
    assert scene_runtime.model_path(installed) == embedded
    override = installed / scene_runtime.FALLBACK_MODEL_PATH
    override.touch()
    assert scene_runtime.model_path(installed) == override
