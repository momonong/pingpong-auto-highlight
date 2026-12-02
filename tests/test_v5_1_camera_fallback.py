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


def test_unrectified_pair_motion_is_invariant_to_detection_order():
    pose = np.zeros((8, 2, 9), dtype=np.float32)
    pose[:, :, 2] = [0.2, 0.32]
    pose[:, 0, 0] = np.linspace(0.25, 0.35, len(pose))
    pose[:, 1, :2] = [0.75, 0.5]
    pose[:, 0, 1] = 0.5
    swapped = pose.copy()
    swapped[::2] = swapped[::2, ::-1]
    np.testing.assert_allclose(scene_global._pair_motion(pose), scene_global._pair_motion(swapped))


def test_point_quality_guard_rejects_a_low_ranked_scene_only():
    head = dict(
        center=np.asarray([0.0]),
        scale=np.asarray([1.0]),
        W0=np.asarray([[1.0]]),
        b0=np.asarray([0.0]),
    )
    scenes = np.asarray([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1]])
    out = scene_ranker._scene_decisions(
        dict(threshold=0.6, margin=0.1, rank=head, minimum_point_quality=2.0),
        scenes,
        np.asarray([[-2.0], [1.0]]),
        np.zeros(2, dtype=bool),
    )
    assert out.admitted.tolist() == [False, True]
    assert out.quality[0] == 0.0 < out.quality[1]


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
    embedded_v55 = embedded.with_name("v5_5_scene_ranker.npz")
    monkeypatch.setattr(scene_runtime, "PACKAGE_V55_MODEL", embedded_v55)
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
    embedded_v55.touch()
    assert scene_runtime.model_path(installed) == embedded_v55
    installed_v55 = installed / scene_runtime.V55_MODEL_PATH
    installed_v55.touch()
    assert scene_runtime.model_path(installed) == installed_v55
