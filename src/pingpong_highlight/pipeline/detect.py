from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import fsum, isfinite

import numpy as np

from pingpong_highlight.config import DEFAULT_CLIP_POST_ROLL_SECONDS, DEFAULT_CLIP_PRE_ROLL_SECONDS
from pingpong_highlight.pipeline.markers import match_laps
from pingpong_highlight.pipeline.models import (
    AudioFeatures,
    ImpactEvent,
    MotionFeatures,
    Point,
    PointCandidate,
    PointDetection,
)

_ACTIVE_MOTION_SCORE = 0.75
_LINGERING_MOTION_SCORE = 0.60
_LEGACY_POST_ROLL_SECONDS = 1.5
_SETTLE_CONTEXT_SECONDS = 1.2
_MAX_MOTION_EXTENSION_SECONDS = 0.5


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Rules for turning impact evidence into individual scored points."""

    minimum_impacts: int = 3
    maximum_impact_gap: float = 1.45
    minimum_point_span: float = 0.5
    maximum_point_span: float = 18.0
    pre_roll: float = DEFAULT_CLIP_PRE_ROLL_SECONDS
    post_roll: float = DEFAULT_CLIP_POST_ROLL_SECONDS
    minimum_point_score_ratio: float = 0.87
    max_points: int | None = None
    target_reel_duration: float = 55.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_point_score_ratio <= 1.0:
            raise ValueError("minimum_point_score_ratio must be between 0 and 1")
        if self.max_points is not None and self.max_points <= 0:
            raise ValueError("max_points must be positive or None")
        if self.target_reel_duration <= 0:
            raise ValueError("target_reel_duration must be positive")
        if not isfinite(self.pre_roll) or self.pre_roll < 0:
            raise ValueError("pre_roll must be finite and nonnegative")
        if not isfinite(self.post_roll) or self.post_roll < 0:
            raise ValueError("post_roll must be finite and nonnegative")


def _motion_level(motion: MotionFeatures, start: float, end: float) -> float:
    if motion.scores.size == 0:
        return 0.0
    selected = (motion.times >= start) & (motion.times <= end)
    if not np.any(selected):
        return 0.0
    values = motion.scores[selected]
    return float(0.55 * np.mean(values) + 0.45 * np.percentile(values, 85))


def _group_impacts(events: list[ImpactEvent], config: DetectionConfig) -> list[list[ImpactEvent]]:
    if not events:
        return []
    groups: list[list[ImpactEvent]] = []
    current = [events[0]]
    for event in events[1:]:
        gap = event.time - current[-1].time
        span = event.time - current[0].time
        if gap > config.maximum_impact_gap or span > config.maximum_point_span:
            groups.append(current)
            current = [event]
        else:
            current.append(event)
    groups.append(current)
    return groups


def _audio_candidates(
    audio: AudioFeatures,
    motion: MotionFeatures,
    config: DetectionConfig,
) -> list[PointCandidate]:
    candidates: list[PointCandidate] = []
    for group in _group_impacts(audio.events, config):
        if len(group) < config.minimum_impacts:
            continue
        span = group[-1].time - group[0].time
        if span < config.minimum_point_span:
            continue

        gaps = np.diff([event.time for event in group])
        rhythmic = float(np.mean((gaps >= 0.16) & (gaps <= 1.05))) if gaps.size else 0.0
        motion_score = _motion_level(motion, group[0].time - 0.4, group[-1].time + 0.4)
        tempo = (len(group) - 1) / max(span, 0.3)
        impact_strength = float(np.mean([event.strength for event in group]))
        score = (
            3.4 * np.log1p(len(group))
            + 1.25 * min(tempo, 3.5)
            + 1.7 * min(motion_score, 4.0)
            + 1.2 * rhythmic
            + 0.7 * impact_strength
            + 0.08 * min(span, 12.0)
        )
        candidates.append(
            PointCandidate(
                start=group[0].time,
                end=group[-1].time,
                score=float(score),
                impact_count=len(group),
                motion_score=motion_score,
                reason=f"{len(group)} rhythmic impact transients within one point",
            )
        )
    return candidates


def _motion_candidates(
    motion: MotionFeatures,
    config: DetectionConfig,
) -> list[PointCandidate]:
    if motion.scores.size == 0:
        return []
    active_indices = np.flatnonzero(motion.scores >= _ACTIVE_MOTION_SCORE)
    if active_indices.size == 0:
        return []

    groups: list[list[int]] = [[int(active_indices[0])]]
    for index in active_indices[1:]:
        group = groups[-1]
        gap = motion.times[index] - motion.times[group[-1]]
        span = motion.times[index] - motion.times[group[0]]
        if gap > 0.85 or span > config.maximum_point_span:
            groups.append([int(index)])
        else:
            group.append(int(index))

    candidates: list[PointCandidate] = []
    for group in groups:
        start = float(motion.times[group[0]])
        end = float(motion.times[group[-1]])
        if len(group) < 5 or end - start < 1.25:
            continue
        values = motion.scores[group]
        motion_score = float(0.5 * np.mean(values) + 0.5 * np.percentile(values, 90))
        score = 2.3 * np.log1p(end - start) + 2.0 * min(motion_score, 6.0)
        candidates.append(
            PointCandidate(
                start=start,
                end=end,
                score=float(score),
                impact_count=0,
                motion_score=motion_score,
                reason="sustained localized play motion (audio fallback)",
            )
        )
    return candidates


def _observed_tail_end(candidate: PointCandidate, motion: MotionFeatures) -> float:
    """Estimate where ongoing motion around the previous cut has room to settle."""
    old_end = candidate.end + _LEGACY_POST_ROLL_SECONDS
    first_after = int(motion.times.searchsorted(old_end))
    active = slice(first_after - 1, first_after + 2)
    if first_after < 1 or first_after + 1 >= motion.times.size:
        return old_end
    if motion.times[first_after + 1] - motion.times[first_after - 1] > 0.5:
        return old_end
    # Follow-through can be weaker than the sustained activity used to detect
    # a point, but must span the previous cut across consecutive samples.
    if not np.all(motion.scores[active] >= _LINGERING_MOTION_SCORE):
        return old_end

    limit = old_end + _MAX_MOTION_EXTENSION_SECONDS
    stop = motion.times.searchsorted(limit, side="right")
    quiet = np.flatnonzero(motion.scores[first_after:stop] < _LINGERING_MOTION_SCORE)
    if quiet.size:
        return float(motion.times[first_after + quiet[0]])
    return min(limit, float(motion.times[-1]))


def _clip_bounds(
    duration: float,
    ordered: list[PointCandidate],
    config: DetectionConfig,
    motion: MotionFeatures | None,
) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for candidate in ordered:
        start = max(0.0, candidate.start - config.pre_roll)
        end = candidate.end + config.post_roll
        if (
            motion is not None
            and candidate.impact_count
            and config.post_roll >= DEFAULT_CLIP_POST_ROLL_SECONDS
        ):
            end = max(end, _observed_tail_end(candidate, motion) + _SETTLE_CONTEXT_SECONDS)
        bounds.append((start, min(end, duration)))

    # Divide only overlapping context. Keep both cores and every available part
    # of the gap covered by the two requested intervals, with no repeated frames.
    for index in range(len(ordered) - 1):
        left_start, left_end = bounds[index]
        right_start, right_end = bounds[index + 1]
        if left_end > right_start:
            midpoint = (ordered[index].end + ordered[index + 1].start) / 2
            divider = min(left_end, max(right_start, midpoint))
            bounds[index] = (left_start, divider)
            bounds[index + 1] = (divider, right_end)

    return [(round(start, 3), min(duration, round(end, 3))) for start, end in bounds]


def _pad_candidates(
    duration: float,
    candidates: list[PointCandidate],
    config: DetectionConfig,
    motion: MotionFeatures,
) -> list[Point]:
    ordered = sorted(candidates, key=lambda candidate: candidate.start)
    bounds = _clip_bounds(duration, ordered, config, motion)
    points: list[Point] = []
    for candidate, (start, end) in zip(ordered, bounds, strict=True):
        if end <= start:
            continue
        points.append(
            Point(
                start=start,
                end=end,
                score=round(candidate.score, 3),
                impact_count=candidate.impact_count,
                motion_score=round(candidate.motion_score, 3),
                reason=candidate.reason,
                rally_start=round(candidate.start, 3),
                rally_end=min(duration, round(candidate.end, 3)),
                rank=candidate.rank or 0,
            )
        )
    return points


def _select_candidates(
    duration: float,
    candidates: list[PointCandidate],
    config: DetectionConfig,
    motion: MotionFeatures | None = None,
    preferred: frozenset[int] = frozenset(),
) -> tuple[list[PointCandidate], list[PointCandidate], float | None]:
    if not candidates:
        return [], [], None

    eligible = [
        index for index, candidate in enumerate(candidates) if candidate.scene_admitted is not False
    ]
    best_score = max((candidates[index].score for index in eligible), default=None)
    score_threshold = (
        best_score * config.minimum_point_score_ratio if best_score is not None else None
    )
    decisions = [
        "scene-filtered" if c.scene_admitted is False else "below-score-threshold"
        for c in candidates
    ]
    passing = {
        index
        for index in eligible
        if score_threshold is not None and candidates[index].score >= score_threshold
    }
    ranked_indices = sorted(
        passing | preferred,
        key=lambda index: (
            index not in preferred,
            -candidates[index].score,
            candidates[index].start,
            candidates[index].end,
        ),
    )

    selected_indices: list[int] = []
    for index in ranked_indices:
        if config.max_points is not None and len(selected_indices) >= config.max_points:
            decisions[index] = "point-cap"
            continue

        proposed = sorted(
            (candidates[i] for i in (*selected_indices, index)),
            key=lambda candidate: candidate.start,
        )
        bounds = _clip_bounds(duration, proposed, config, motion)
        durations = [end - start for start, end in bounds]
        if min(durations) <= 0 or fsum(durations) - config.target_reel_duration > 1e-9:
            decisions[index] = "duration-budget"
            continue

        decisions[index] = "selected"
        selected_indices.append(index)

    rank_by_index = {index: rank for rank, index in enumerate(selected_indices, start=1)}
    decided_candidates = [
        replace(
            candidate,
            selection=decisions[index],
            rank=rank_by_index.get(index),
        )
        for index, candidate in enumerate(candidates)
    ]
    selected_candidates = [decided_candidates[index] for index in selected_indices]
    return (
        decided_candidates,
        selected_candidates,
        score_threshold,
    )


def detect_points(
    duration: float,
    audio: AudioFeatures,
    motion: MotionFeatures,
    config: DetectionConfig | None = None,
    *,
    rank_candidates: Callable[[list[PointCandidate]], list[PointCandidate]] | None = None,
    marker_offsets: list[float] | None = None,
) -> PointDetection:
    config = config or DetectionConfig()
    raw_candidates = _audio_candidates(audio, motion, config)
    if not raw_candidates:
        raw_candidates = _motion_candidates(motion, config)
    if raw_candidates and rank_candidates is not None:
        raw_candidates = rank_candidates(raw_candidates)
    offsets = marker_offsets or []
    matches = match_laps(raw_candidates, offsets)
    candidates, selected_candidates, score_threshold = _select_candidates(
        duration,
        raw_candidates,
        config,
        motion,
        preferred=frozenset(indices[0] for indices in matches if len(indices) == 1),
    )
    marker_results = []
    for offset, indices in zip(offsets, matches, strict=True):
        if len(indices) == 1:
            candidate = candidates[indices[0]]
            marker_results.append(
                {
                    "offset": offset,
                    "rally_end": round(candidate.end, 3),
                    "status": candidate.selection,
                    "rank": candidate.rank,
                }
            )
        else:
            marker_results.append(
                {"offset": offset, "status": "ambiguous" if indices else "unmatched"}
            )
    points = _pad_candidates(duration, selected_candidates, config, motion)
    return PointDetection(
        candidates=sorted(candidates, key=lambda candidate: candidate.start),
        points=points,
        marker_results=marker_results,
        effective_score_threshold=(
            round(score_threshold, 6) if score_threshold is not None else None
        ),
    )
