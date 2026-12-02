from pathlib import Path

import numpy as np
import pytest

from pingpong_highlight.pipeline.media import MediaError, SceneInputUnavailable
from pingpong_highlight.pipeline.models import MediaInfo
from pingpong_highlight.pipeline.scene_vision import TableAssessment


def test_temporal_context_keeps_a_measured_quiet_shoulder():
    from pingpong_highlight.pipeline.scene_v55_motion import context_values

    trace = np.zeros((60, 5), dtype=np.float32)
    trace[12:48, :2] = 2
    values = context_values(trace, 1, 4)
    assert values["pixel_long_pixel24_joint_quiet_share"] == 1
    assert values["pixel_long_pixel24_joint_longest_quiet_s"] == 1
    assert values["pixel_long_pixel24_context_support"] == pytest.approx(2 / 48)
    with pytest.raises(SceneInputUnavailable, match="adjacent context"):
        context_values(trace, 0, 5)


def test_unrectified_calibration_uses_observed_pair_and_rejects_one_person():
    from pingpong_highlight.pipeline.scene_v55_calibration import calibrate

    detections = np.full((24, 16, 7), np.nan, dtype=np.float32)
    detections[:, 0, :4] = [105, 168, 146, 0.97]
    detections[:, 1, :4] = [344, 140, 107, 0.93]
    detections[:2, 2, :4] = [227, 130, 91, 0.98]
    assessment = TableAssessment(None, 0, None, None, "unavailable")
    player = calibrate(detections, assessment, np.arange(24))
    np.testing.assert_allclose(player.anchors[:, :3], [[105, 168, 146], [344, 140, 107]])
    np.testing.assert_array_equal(player.axis_support, [0, 0])
    detections[:, 1] = np.nan
    with pytest.raises(SceneInputUnavailable, match="two playing ends"):
        calibrate(detections, assessment, np.arange(24))


def test_extractor_reports_invalid_source_windows_before_loading_models():
    from pingpong_highlight.pipeline.scene_v55_features import extract

    path = Path("test.mp4")
    info = MediaInfo(path, 8.0, 480, 272, 30.0, "h264", True)
    with pytest.raises(MediaError, match="window"):
        extract(path, info, [(3, 9)], pose_path=path, appearance_path=path, use_cuda=False)


def test_table_end_lines_keep_the_entire_surface_across_the_net():
    import cv2

    from pingpong_highlight.pipeline.scene_v55_table import table_surface

    view = np.full((216, 384, 3), (120, 142, 176), dtype=np.uint8)
    polygon = np.array([[96, 114], [212, 122], [246, 82], [166, 79]], dtype=np.int32)
    cv2.fillConvexPoly(view, polygon, (211, 165, 149))
    cv2.polylines(view, [polygon], True, (244, 244, 244), 1)
    cv2.line(view, (141, 94), (233, 97), (244, 244, 244), 1)
    table = table_surface(view)
    assert table is not None
    np.testing.assert_allclose(table * [384, 216], polygon, atol=5)
