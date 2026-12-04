from datetime import UTC, datetime

from pingpong_highlight.db import JobRecord, UploadRecord
from pingpong_highlight.web import _job_payload


def job_payload(name, result, tmp_path):
    created = datetime(2026, 12, 4, tzinfo=UTC).isoformat()
    job = JobRecord(
        id="job-identity", upload_id="upload-identity", status="completed", progress=1,
        stage="completed", error=None, result=result, created_at=created, updated_at=created,
    )
    upload = UploadRecord(
        id=job.upload_id, filename=name, size=1, offset=1, content_type="video/mp4",
        status="completed", path=tmp_path / "storage-hash.mp4", job_id=job.id,
        created_at=created, updated_at=created,
    )
    return _job_payload(job, upload=upload, root_path="/pingpong")


def test_job_uses_capture_day_and_title_without_changing_media_identifiers(tmp_path):
    name = "PXL_20261128_074945585.mp4"
    payload = job_payload(name, {
        "recording_date": "2026-11-28",
        "display_title": "第二場 · 雙打練習",
        "files": [
            {"kind": "reel", "name": "best_points_reel.mp4"},
            {"kind": "point", "name": "point_001_rank_01.mp4"},
        ],
    }, tmp_path)
    assert payload["recording_date"] == "2026-11-28"
    assert payload["recording_time"] == "07:49:45"
    assert payload["display_title"] == "第二場 · 雙打練習"
    assert payload["filename"] == name
    point = payload["result"]["files"][1]
    assert point["url"].endswith("/job-identity/files/point_001_rank_01.mp4")
    assert point["download_name"] == "2026-11-28_第二場 · 雙打練習_第 1 球.mp4"


def test_capture_metadata_is_validated_and_preserves_its_calendar_day(tmp_path):
    payload = job_payload("週六練習.mov", {
        "recording_date": "2026-02-30",
        "recorded_at": "2026-12-02T23:55:00-05:00",
        "display_title": "clip_003.mp4",
    }, tmp_path)
    assert payload["recording_date"] == "2026-12-02"
    assert payload["recording_time"] == "23:55:00"
    assert payload["display_title"] == "週六練習"
    assert payload["created_at"].startswith("2026-12-04")


def test_unknown_legacy_recordings_hide_machine_names_and_upload_dates(tmp_path):
    opaque = "dd7fb7c3cc4a94ee39791b174552234f.mp4"
    payload = job_payload(opaque, {
        "source_name": "best_points_reel.mp4",
        "media": {"creation_time": "2026-12-03T16:00:00Z"},
    }, tmp_path)
    assert payload["recording_date"] is None
    assert payload["recording_time"] is None
    assert payload["display_title"] is None
    assert payload["source_name"] == opaque


def test_pixel_name_parses_only_valid_calendar_dates_and_times(tmp_path):
    valid = job_payload("PXL_20240229_230015987.MP.mp4", {}, tmp_path)
    invalid_date = job_payload("PXL_20230229_230015987.mp4", {}, tmp_path)
    invalid_time = job_payload("PXL_20241202_256015987.mp4", {}, tmp_path)
    assert valid["recording_date"] == "2024-02-29"
    assert valid["recording_time"] == "23:00:15"
    assert valid["display_title"] is None
    for item in [invalid_date, invalid_time]:
        assert item["recording_date"] is None
        assert item["recording_time"] is None
        assert item["display_title"] is None
