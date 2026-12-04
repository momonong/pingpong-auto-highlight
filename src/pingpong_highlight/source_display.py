"""Presentation metadata for a job's source recording."""

import re
from collections.abc import Mapping
from datetime import date, datetime

_VIDEO_EXT = re.compile(r"\.(?:mp4|mov|m4v|mkv|avi|webm|hevc)$", re.IGNORECASE)
_PIXEL_STEM = re.compile(
    r"PXL_([0-9]{8})_([0-9]{6})(?:[0-9]{3})?(?:[._~][A-Za-z0-9._~-]+)?",
    re.IGNORECASE,
)
_MACHINE_STEM = re.compile(
    r"(?:[0-9a-f]{24,128}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    r"|(?:source|upload|video|original)[_-][0-9a-f]{8,128}"
    r"|(?:point|highlight|clip)_\d+(?:_rank_\d+)?|(?:best|selected)_points_reel)",
    re.IGNORECASE,
)
_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _source_stem(value: object) -> str:
    if not isinstance(value, str):
        return ""
    basename = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
    return _VIDEO_EXT.sub("", basename)


def _human_title(value: object) -> str | None:
    stem = _source_stem(value)
    if (
        not stem
        or not stem.isprintable()
        or stem.casefold().startswith("pxl_")
        or _MACHINE_STEM.fullmatch(stem)
    ):
        return None
    return stem


def _day(value: object) -> str | None:
    if not isinstance(value, str) or not _ISO_DAY.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def _recorded_at(value: object) -> tuple[str | None, str | None]:
    by_day = _day(value)
    if by_day is not None:
        return by_day, None
    if not isinstance(value, str) or not re.match(
        r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}", value
    ):
        return None, None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None, None
    return moment.date().isoformat(), moment.time().isoformat(timespec="seconds")


def _pixel_capture(value: object) -> tuple[str | None, str | None]:
    match = _PIXEL_STEM.fullmatch(_source_stem(value))
    if not match:
        return None, None
    try:
        moment = datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
    except ValueError:
        return None, None
    return moment.date().isoformat(), moment.time().isoformat(timespec="seconds")


def source_display_metadata(
    original_filename: str | None, result: Mapping[str, object]
) -> dict[str, str | None]:
    report_media = result.get("media")
    camera = report_media if isinstance(report_media, Mapping) else {}
    names = (original_filename, result.get("source_name"))
    captures = (
        _recorded_at(result.get("recorded_at")),
        _recorded_at(camera.get("recorded_at")),
        *(_pixel_capture(name) for name in names),
    )
    recording_date = (
        _day(result.get("recording_date"))
        or _day(camera.get("recording_date"))
        or next((day for day, _ in captures if day is not None), None)
    )
    recording_time = next(
        (time for day, time in captures if day == recording_date and time is not None), None
    )
    titles = (result.get("display_title"), *names)
    display_title = next((title for value in titles if (title := _human_title(value))), None)
    # Do not convert the camera's calendar day to the server's or viewer's timezone.
    return {
        "recording_date": recording_date,
        "recording_time": recording_time,
        "display_title": display_title,
    }
