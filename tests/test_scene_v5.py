import numpy as np
import pytest

from pingpong_highlight.pipeline import (
    scene_audio,
    scene_cadence,
    scene_features,
    scene_pose,
    scene_ranker,
    scene_vision,
)
from pingpong_highlight.pipeline.detect import DetectionConfig, _select_candidates
from pingpong_highlight.pipeline.models import PointCandidate


def test_acoustic_normalization_removes_recorded_gain():
    base = np.full(1200, -67.0, np.float32)
    for index in range(30, 1150, 33):
        base[index - 1 : index + 2] = [-62, -43, -53]
    a, b = [
        scene_audio.normalize(db, *scene_audio.session_standardize([db])[0])
        for db in (base, base + 15)
    ]
    assert len(a.peaks) > 30
    np.testing.assert_allclose(a.peaks, b.peaks)
    np.testing.assert_allclose(a.local_snr, b.local_snr, atol=1e-5)
    np.testing.assert_allclose(a.region_z, b.region_z, atol=1e-5)
    assert b.floor_db - a.floor_db == 15


def test_table_homography_runs_in_relative_units():
    pytest.importorskip("cv2")
    corners = np.array([[0.25, 0.65], [0.71, 0.62], [0.62, 0.42], [0.34, 0.43]])
    h, area = scene_vision.corners_to_homography(corners)
    assert 0 < area < 0.25
    x, y = scene_vision.project(
        h, corners[:, 0] * scene_vision.WIDTH, corners[:, 1] * scene_vision.HEIGHT
    )
    np.testing.assert_allclose(x, [0, 1, 1, 0], atol=1e-6)
    np.testing.assert_allclose(y, [0, 0, 1, 1], atol=1e-6)
    with pytest.raises(ValueError, match="quadrilateral"):
        scene_vision.corners_to_homography(corners[[0, 2, 1, 3]])


def test_only_match_invokes_quality_ranking(monkeypatch):
    values = np.zeros((3, len(scene_features.FEATURES)), np.float32)
    values[:, 0] = [1, 2, 3]
    probabilities = np.array([[0.82, 0.13, 0.05], [0.55, 0.43, 0.02], [0.04, 0.06, 0.90]])
    monkeypatch.setattr(scene_ranker, "probabilities", lambda *_: probabilities)
    calls = []

    def score(_weights, batch):
        calls.extend(batch[:, 0])
        return np.ones((len(batch), 1))

    monkeypatch.setattr(scene_ranker, "mlp", score)
    result = scene_ranker.predict(
        {"scene": {}, "rank": {}, "threshold": 0.56, "margin": 0.12}, values
    )
    assert calls == [1]
    assert result.admitted.tolist() == [True, False, False]
    assert result.quality[0] > 0
    assert result.quality[1:].tolist() == [0, 0]


def test_studio_applies_scene_filter_before_relative_score_threshold():
    drill = PointCandidate(
        0, 4, 0.99, 10, 1.0, "drill", scene_type="warm_up_drill", scene_admitted=False
    )
    match = PointCandidate(
        5, 9, 0.39, 8, 1.0, "match", scene_type="match_play", scene_admitted=True
    )
    rows, selected, threshold = _select_candidates(20, [drill, match], DetectionConfig())
    assert [r.selection for r in rows] == ["scene-filtered", "selected"]
    assert selected[0].start == 5 and threshold == pytest.approx(0.39 * 0.87)
    _, selected, threshold = _select_candidates(20, [drill], DetectionConfig())
    assert not selected and threshold is None


def test_studio_rejects_experimental_model_weights(tmp_path):
    size = len(scene_features.FEATURES)

    def head(outputs):
        return {
            "center": np.zeros(size),
            "scale": np.ones(size),
            "W0": np.zeros((outputs, size)),
            "b0": np.zeros(outputs),
        }

    artifact = tmp_path / "candidate.npz"
    np.savez(
        artifact,
        **scene_ranker.artifact_fields(
            {
                "scene": head(3),
                "rank": head(1),
                "threshold": 0.5,
                "margin": 0.0,
                "loso_accepted": False,
            }
        ),
    )
    with pytest.raises(ValueError, match="unaccepted"):
        scene_ranker.load(artifact)
    assert scene_ranker.load(artifact, require_acceptance=False)["threshold"] == 0.5


def test_studio_requires_five_fold_acceptance_metrics(tmp_path):
    size = len(scene_features.FEATURES)
    scale = {"center": np.zeros(size), "scale": np.ones(size)}
    scene_size = size + scene_pose.DIMENSION
    cadence_size = scene_cadence.DIMENSION
    artifact = tmp_path / "model.npz"
    model = {
        "scene": {
            "center": np.zeros(scene_size),
            "scale": np.ones(scene_size),
            "W0": np.zeros((3, scene_size)),
            "b0": np.zeros(3),
        },
        "rank": scale | {"W0": np.zeros((1, size)), "b0": np.zeros(1)},
        "cadence": {
            "center": np.zeros(cadence_size),
            "scale": np.ones(cadence_size),
            "W0": np.zeros((3, cadence_size)),
            "b0": np.zeros(3),
        },
        "cadence_cutoff": 0.02,
        "threshold": 0.6,
        "margin": 0.03,
        "loso_accepted": True,
        "loso_folds": 5,
        "loso_match_recall": 0.75,
        "loso_drill_rate": 0.20,
        "loso_rescued_matches": 5,
        "loso_excluded_original_drills": 4,
    }
    np.savez(artifact, **scene_ranker.artifact_fields(model))
    loaded = scene_ranker.load(artifact)
    assert loaded["threshold"] == 0.6
    assert loaded["pose_weights"] == artifact.with_name(scene_pose.FILENAME)
    for invalid in ({"loso_drill_rate": 0.21}, {"loso_excluded_original_drills": 3}):
        np.savez(artifact, **scene_ranker.artifact_fields(model | invalid))
        with pytest.raises(ValueError, match="five-session acceptance"):
            scene_ranker.load(artifact)


def test_cadence_filters_practice_before_ranking():
    n = len(scene_features.FEATURES)
    p = scene_pose.DIMENSION
    c = scene_cadence.DIMENSION

    def pack(size, bias):
        return {
            "center": np.zeros(size),
            "scale": np.ones(size),
            "W0": np.zeros((len(bias), size)),
            "b0": np.array(bias),
        }

    shadow = pack(c, [3.0, 0.0, 0.0])
    shadow["W0"][1, 0] = 3
    input_cadence = np.zeros((3, c))
    input_cadence[1, 0] = 2
    result = scene_ranker.predict(
        {
            "scene": pack(n + p, [4.0, 0.0, 0.0]),
            "rank": pack(n, [1.0]),
            "threshold": 0.5,
            "margin": 0.0,
            "cadence": shadow,
            "cadence_cutoff": 0.02,
        },
        np.zeros((3, n)),
        pose=np.zeros((3, p)),
        cadence=input_cadence,
        regularity=np.array([np.inf, 0.1, 0.001]),
    )
    assert result.admitted.tolist() == [True, False, False]
    assert result.scene.tolist() == [0, 1, 1]
    assert result.cadence_filtered.tolist() == [False, True, True]
    assert result.quality[0] > 0
    assert result.quality[1:].tolist() == [0, 0]
