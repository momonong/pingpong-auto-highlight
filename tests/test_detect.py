from __future__ import annotations

import numpy as np
import pytest

from pingpong_highlight.pipeline.detect import (
    DetectionConfig,
    _select_candidates,
    detect_points,
)
from pingpong_highlight.pipeline.models import (
    AudioFeatures,
    ImpactEvent,
    MotionFeatures,
    PointCandidate,
)


def _candidate(start: float, score: float, duration: float = 1.0) -> PointCandidate:
    return PointCandidate(
        start=start,
        end=start + duration,
        score=score,
        impact_count=3,
        motion_score=1.0,
        reason="test candidate",
    )


def test_audio_events_form_ranked_padded_point() -> None:
    events = [ImpactEvent(time=time, strength=1.0) for time in (5.0, 5.4, 5.9, 6.3, 6.8)]
    audio = AudioFeatures(np.empty(0), np.empty(0), events)
    motion_times = np.arange(0, 12, 0.125)
    motion_scores = np.where((motion_times >= 4.8) & (motion_times <= 7.0), 1.8, 0.1)
    motion = MotionFeatures(motion_times, motion_scores)

    detection = detect_points(12.0, audio, motion)

    assert len(detection.candidates) == 1
    assert len(detection.points) == 1
    assert detection.points[0].start == 2.0
    assert detection.points[0].end == 9.5
    assert detection.points[0].rally_start == 5.0
    assert detection.points[0].rally_end == 6.8
    assert detection.points[0].to_dict()["pre_context_seconds"] == 3.0
    assert detection.points[0].to_dict()["post_context_seconds"] == 2.7
    assert detection.points[0].impact_count == 5
    assert detection.points[0].rank == 1


def test_separate_points_are_ranked_but_returned_chronologically() -> None:
    events = [
        *[ImpactEvent(time=time, strength=0.8) for time in (3.0, 3.5, 4.0)],
        *[ImpactEvent(time=time, strength=1.2) for time in (14.0, 14.4, 14.8, 15.2, 15.6)],
    ]
    detection = detect_points(
        20.0,
        AudioFeatures(np.empty(0), np.empty(0), events),
        MotionFeatures.empty(),
        DetectionConfig(minimum_point_score_ratio=0.0),
    )

    assert len(detection.points) == 2
    assert detection.points[0].start < detection.points[1].start
    assert detection.points[0].rank == 2
    assert detection.points[1].rank == 1


def test_nearby_points_share_the_quiet_gap_instead_of_merging() -> None:
    events = [
        *[ImpactEvent(time=time, strength=1.0) for time in (3.0, 3.4, 3.8)],
        *[ImpactEvent(time=time, strength=1.0) for time in (5.4, 5.8, 6.2)],
    ]
    detection = detect_points(
        10.0,
        AudioFeatures(np.empty(0), np.empty(0), events),
        MotionFeatures.empty(),
    )

    assert len(detection.candidates) == 2
    assert detection.points[0].end == detection.points[1].start == 4.6


def test_source_boundaries_report_the_actual_context() -> None:
    events = [ImpactEvent(time=time, strength=1.0) for time in (1.0, 1.4, 1.8)]
    detection = detect_points(
        3.2126, AudioFeatures(np.empty(0), np.empty(0), events), MotionFeatures.empty()
    )

    point = detection.points[0].to_dict()
    assert (point["start"], point["end"]) == (0, 3.2126)
    assert (point["rally_start"], point["rally_end"]) == (1.0, 1.8)
    assert point["pre_context_seconds"] == 1.0
    assert point["post_context_seconds"] == 1.413


@pytest.mark.parametrize(
    ("active_times", "expected_end"),
    [
        ((2522.0, 2522.125, 2522.25), 2523.575),
        ((2522.375, 2522.5), 2523.324),
        ((2522.125,), 2523.324),
        ((2522.0, 2522.125, 2522.25, 2522.375, 2522.5, 2522.625), 2523.824),
    ],
)
def test_lingering_motion_can_extend_the_tail_without_relabeling_the_rally(
    active_times: tuple[float, ...], expected_end: float
) -> None:
    # Three impact times and the 8 fps sample clock from the A07 blind review.
    events = [ImpactEvent(time=time, strength=1.0) for time in (2519.664, 2520.144, 2520.624)]
    times = np.arange(2519.0, 2525.0, 0.125)
    motion = MotionFeatures(times, np.where(np.isin(times, active_times), 0.65, 0.0))

    detection = detect_points(2600.0, AudioFeatures(np.empty(0), np.empty(0), events), motion)

    point = detection.points[0].to_dict()
    assert (point["clip_start"], point["clip_end"]) == (2516.664, expected_end)
    assert (point["rally_start"], point["rally_end"]) == (2519.664, 2520.624)
    assert point["post_context_seconds"] == round(expected_end - 2520.624, 3)

    old = detect_points(
        2600.0,
        AudioFeatures(np.empty(0), np.empty(0), events),
        motion,
        DetectionConfig(pre_roll=1.5, post_roll=1.5),
    )
    assert (old.points[0].start, old.points[0].end) == (2518.164, 2522.124)


def test_motion_only_fallback_works_without_audio() -> None:
    times = np.arange(0, 10, 0.125)
    scores = np.zeros_like(times)
    scores[(times >= 3.0) & (times <= 6.0)] = 1.5

    detection = detect_points(
        10.0,
        AudioFeatures.empty(),
        MotionFeatures(times, scores),
    )

    assert len(detection.points) == 1
    assert detection.points[0].impact_count == 0
    assert "audio fallback" in detection.points[0].reason


def test_reel_budget_counts_full_padded_duration_for_direct_cuts() -> None:
    events = [
        *[ImpactEvent(time=time, strength=1.0) for time in (3.0, 3.4, 3.8)],
        *[ImpactEvent(time=time, strength=0.9) for time in (12.0, 12.4, 12.8)],
    ]
    detection = detect_points(
        20.0,
        AudioFeatures(np.empty(0), np.empty(0), events),
        MotionFeatures.empty(),
        DetectionConfig(
            max_points=2,
            target_reel_duration=7.5,
            minimum_point_score_ratio=0.0,
            pre_roll=1.5,
            post_roll=1.5,
        ),
    )

    assert len(detection.candidates) == 2
    assert len(detection.points) == 1
    assert detection.points[0].duration == 3.8


def test_reel_budget_counts_shared_context_only_once() -> None:
    events = [
        *[ImpactEvent(time=time, strength=1.0) for time in (3.0, 3.4, 3.8)],
        *[ImpactEvent(time=time, strength=1.0) for time in (5.4, 5.8, 6.2)],
    ]
    audio = AudioFeatures(np.empty(0), np.empty(0), events)

    fitting = detect_points(
        10.0,
        audio,
        MotionFeatures.empty(),
        DetectionConfig(pre_roll=3.0, post_roll=2.7, target_reel_duration=8.9),
    )
    over_budget = detect_points(
        10.0,
        audio,
        MotionFeatures.empty(),
        DetectionConfig(pre_roll=3.0, post_roll=2.7, target_reel_duration=8.899),
    )

    assert [(point.start, point.end) for point in fitting.points] == [(0, 4.6), (4.6, 8.9)]
    assert len(over_budget.points) == 1
    assert sum(c.selection == "duration-budget" for c in over_budget.candidates) == 1


def test_relative_threshold_accepts_equality_and_rejects_lower_scores() -> None:
    candidates = [
        _candidate(1.0, 10.0),
        _candidate(4.0, 8.7),
        _candidate(7.0, 8.699),
    ]

    decisions, selected, threshold = _select_candidates(
        20.0,
        candidates,
        DetectionConfig(minimum_point_score_ratio=0.87, target_reel_duration=20.0),
    )

    assert threshold == 8.7
    assert [candidate.score for candidate in selected] == [10.0, 8.7]
    assert [candidate.selection for candidate in decisions] == [
        "selected",
        "selected",
        "below-score-threshold",
    ]


def test_candidate_report_keeps_threshold_debugging_precision() -> None:
    candidate = _candidate(1.0, 12.3456784)

    assert candidate.to_dict()["score"] == 12.345678


def test_default_selection_has_no_six_point_quota() -> None:
    candidates = [_candidate(index * 3.0, 10.0) for index in range(7)]

    decisions, selected, _threshold = _select_candidates(
        25.0,
        candidates,
        DetectionConfig(target_reel_duration=100.0),
    )

    assert len(selected) == 7
    assert all(candidate.selection == "selected" for candidate in decisions)


def test_explicit_point_cap_remains_an_optional_safety_limit() -> None:
    candidates = [_candidate(index * 3.0, 10.0) for index in range(4)]

    decisions, selected, _threshold = _select_candidates(
        20.0,
        candidates,
        DetectionConfig(max_points=2, target_reel_duration=20.0),
    )

    assert len(selected) == 2
    assert [candidate.selection for candidate in decisions] == [
        "selected",
        "selected",
        "point-cap",
        "point-cap",
    ]


def test_budget_does_not_force_a_minimum_number_of_points() -> None:
    decisions, selected, _threshold = _select_candidates(
        10.0,
        [_candidate(1.0, 10.0, duration=4.0)],
        DetectionConfig(target_reel_duration=3.0),
    )

    assert selected == []
    assert decisions[0].selection == "duration-budget"


def test_rejected_neighbour_does_not_trim_selected_point_context() -> None:
    events = [
        *[ImpactEvent(time=time, strength=1.0) for time in (3.0, 3.4, 3.8)],
        *[ImpactEvent(time=time, strength=0.1) for time in (5.4, 5.8, 6.2)],
    ]

    detection = detect_points(
        10.0,
        AudioFeatures(np.empty(0), np.empty(0), events),
        MotionFeatures.empty(),
        DetectionConfig(minimum_point_score_ratio=0.99),
    )

    assert len(detection.candidates) == 2
    assert len(detection.points) == 1
    assert detection.points[0].rally_end == 3.8
    assert detection.points[0].end == 6.5
