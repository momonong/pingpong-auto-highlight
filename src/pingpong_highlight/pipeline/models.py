from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class MediaInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    has_audio: bool
    audio_codec: str | None = None
    rotation: int = 0
    video_profile: str | None = None
    pixel_format: str | None = None
    creation_time: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Container timestamps can denote recording end. Do not expose as a start time.
        del data["creation_time"]
        data["path"] = str(self.path)
        return data


@dataclass(frozen=True, slots=True)
class ImpactEvent:
    time: float
    strength: float


@dataclass(slots=True)
class AudioFeatures:
    times: np.ndarray
    scores: np.ndarray
    events: list[ImpactEvent]

    @classmethod
    def empty(cls) -> AudioFeatures:
        return cls(np.empty(0), np.empty(0), [])


@dataclass(slots=True)
class MotionFeatures:
    times: np.ndarray
    scores: np.ndarray

    @classmethod
    def empty(cls) -> MotionFeatures:
        return cls(np.empty(0), np.empty(0))


@dataclass(frozen=True, slots=True)
class Point:
    start: float
    end: float
    score: float
    impact_count: int
    motion_score: float
    rank: int = 0
    reason: str = ""
    rally_start: float | None = None
    rally_end: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        rally_start = self.start if self.rally_start is None else self.rally_start
        rally_end = self.end if self.rally_end is None else self.rally_end
        return asdict(self) | {
            "clip_start": self.start,
            "clip_end": self.end,
            "rally_start": rally_start,
            "rally_end": rally_end,
            "duration": round(self.duration, 3),
            "rally_duration": round(rally_end - rally_start, 3),
            "pre_context_seconds": round(rally_start - self.start, 3),
            "post_context_seconds": round(self.end - rally_end, 3),
        }


@dataclass(frozen=True, slots=True)
class PointCandidate:
    start: float
    end: float
    score: float
    impact_count: int
    motion_score: float
    reason: str
    selection: str = "candidate"
    rank: int | None = None
    scene_type: str | None = None
    scene_admitted: bool | None = None
    scene_match_probability: float | None = None
    scene_cadence_filtered: bool | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        result = {
            "rally_start": round(self.start, 3),
            "rally_end": round(self.end, 3),
            "rally_duration": round(self.duration, 3),
            "score": round(self.score, 6),
            "impact_count": self.impact_count,
            "motion_score": round(self.motion_score, 6),
            "reason": self.reason,
            "selection": self.selection,
            "rank": self.rank,
        }
        if self.scene_type is not None:
            result["scene"] = {
                "type": self.scene_type,
                "admitted": self.scene_admitted,
                "match_probability": self.scene_match_probability,
                "cadence_filtered": self.scene_cadence_filtered,
            }
        return result


@dataclass(slots=True)
class PointDetection:
    candidates: list[PointCandidate]
    points: list[Point]
    effective_score_threshold: float | None = None
    marker_results: list[dict[str, Any]] = field(default_factory=list)
