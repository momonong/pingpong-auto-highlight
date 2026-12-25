from __future__ import annotations

import base64
import secrets
import shutil
import subprocess
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pingpong_highlight.config import Settings
from pingpong_highlight.pipeline import processor
from pingpong_highlight.pipeline.detect import DetectionConfig, detect_points
from pingpong_highlight.pipeline.markers import recording_offsets
from pingpong_highlight.pipeline.models import (
    AudioFeatures,
    ImpactEvent,
    MediaInfo,
    MotionFeatures,
)
from pingpong_highlight.web import create_app

START = int(datetime(2025, 12, 14, 15, tzinfo=UTC).timestamp())
NAME = "PXL_20251214_150000250.mp4"
MARK = "/api/highlights/markers"


@pytest.fixture
def server(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "workspace",
        bootstrap_admin_password=secrets.token_urlsafe(),
        legacy_token_auth_enabled=True,
        upload_token=secrets.token_urlsafe(),
    )
    with TestClient(create_app(settings)) as client:
        yield client


def sign_in(client):
    settings = client.app.state.settings
    login = client.post(
        "/api/auth/login",
        json={
            "username": settings.bootstrap_admin_username,
            "password": settings.bootstrap_admin_password,
        },
    )
    assert login.status_code == 200
    return login.json()["id"]


def approve(client, user, code):
    return client.post(
        "/api/garmin/approve",
        headers={"X-HighlightCraft-Watch": "approve"},
        json={"code": code, "user_id": user},
    )


def watch(client):
    challenge = client.post("/api/garmin/pair", json={}).json()
    header = {"Authorization": "Bearer " + challenge["token"]}
    return header, challenge["code"]


def test_mark_is_write_only_idempotent_owner_scoped_and_revocable(server):
    headers, code = watch(server)
    body = {"occurred_at": START + 6}
    assert len(code) == 8 and code.isdigit()
    assert server.get("/api/garmin/status", headers=headers).json() == {"state": "pending"}
    assert server.post(MARK, headers=headers, json=body).status_code == 401
    assert server.get("/api/garmin", headers=headers).status_code == 401
    assert (
        server.get(
            "/api/garmin", headers={"X-Upload-Token": server.app.state.settings.upload_token}
        ).status_code
        == 401
    )
    user = sign_in(server)
    assert server.post(MARK, json=body).status_code == 401
    assert approve(server, "0" * 32, code).status_code == 403
    assert approve(server, user, code).status_code == 204
    assert approve(server, user, code).status_code == 410
    assert server.get("/api/garmin/status", headers=headers).json()["state"] == "linked"
    for bad in ("123", 1.25, int(time.time()) + 3600, START * 1000):
        assert server.post(MARK, headers=headers, json={"occurred_at": bad}).status_code == 422
    assert server.post(MARK, headers=headers, json=body | {"user_id": user}).status_code == 422
    for _ in range(2):
        assert server.post(MARK, headers=headers, json=body).json() == body
    assert server.get("/api/garmin").json() == {"linked": True, "last_mark": START + 6}
    db = server.app.state.database
    assert db.garmin_marker_times(user, START, START + 6) == []
    assert db.garmin_marker_times("someone-else", START, START + 7) == []
    assert db.garmin_marker_times(user, START, START + 7) == [START + 6]
    with db._connect() as conn:
        row = conn.execute("SELECT * FROM garmin_markers").fetchone()
        assert row["received_at"] > row["occurred_at"]
        assert conn.execute("SELECT code FROM garmin_devices").fetchone()[0] is None
    assert server.post("/api/garmin/revoke").status_code == 403
    assert (
        server.post("/api/garmin/revoke", headers={"X-HighlightCraft-Watch": user}).status_code
        == 204
    )
    assert server.post(MARK, headers=headers, json=body).status_code == 401
    server.cookies.clear()
    for path in ("/api/auth/me", "/api/garmin", "/api/jobs"):
        assert server.get(path, headers=headers).status_code == 401


def test_stale_code_does_not_unlink_working_watch_and_password_change_revokes(server):
    user = sign_in(server)
    header, code = watch(server)
    assert approve(server, user, code).status_code == 204
    new_header, new_code = watch(server)
    db = server.app.state.database
    with db._connect() as conn:
        conn.execute("UPDATE garmin_devices SET expires_at=0 WHERE code IS NOT NULL")
    assert approve(server, user, new_code).status_code == 410
    assert server.get("/api/garmin/status", headers=new_header).status_code == 401
    assert server.get("/api/garmin/status", headers=header).json()["state"] == "linked"
    db.update_user(user, password_hash=secrets.token_hex())
    assert server.get("/api/garmin/status", headers=header).status_code == 401


def test_verify_start_or_end_but_never_assume_upload_time():
    media = MediaInfo(Path("opaque"), 60, 640, 480, 30, "h264", True)

    def lookup(start, end):
        assert (start, end) == (START + 0.25, START + 60.25)
        return [START + 7]

    for tag in ("2025-12-14T15:00:00Z", "2025-12-14T23:01:00+08:00"):
        assert recording_offsets(NAME, replace(media, creation_time=tag), lookup) == ([6.75], False)
    for tag in ("2025-12-14T15:00:00", "2025-12-14T23:00:00Z", None, "broken"):
        assert recording_offsets(NAME, replace(media, creation_time=tag), lookup) == ([], True)
    for name in ("copy.mp4", "PXL_20251214_150000250_trim.mp4", "PXL_20251314_150000250.mp4"):
        assert recording_offsets(name, media, lookup) == ([], False)


def rallies():
    audio = AudioFeatures.empty()
    audio.events = [ImpactEvent(t, 1) for t in (2, 2.4, 2.8, 18, 18.4, 18.8, 23, 23.4, 23.8)]
    return audio


def test_marks_beat_scores_once_and_keep_cut_budget():
    def rank(candidates):
        return [
            replace(c, score=9 if i == 0 else 1, scene_admitted=i == 0)
            for i, c in enumerate(candidates)
        ]

    def detect(offsets, budget=8):
        return detect_points(
            40,
            rallies(),
            MotionFeatures.empty(),
            DetectionConfig(target_reel_duration=budget),
            rank_candidates=rank,
            marker_offsets=offsets,
        )

    assert [p.rally_end for p in detect([]).points] == [2.8]
    tagged = detect([20, 21, 24, 39])
    assert [p.rally_end for p in tagged.points] == [18.8]
    assert [r["status"] for r in tagged.marker_results] == [
        "selected",
        "selected",
        "ambiguous",
        "unmatched",
    ]
    assert tagged.candidates[0].selection == "duration-budget"
    assert tagged.effective_score_threshold == 7.83
    assert detect([20], 1).marker_results[0]["status"] == "duration-budget"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_device_to_upload_to_rendered_reel(server, tmp_path, monkeypatch):
    # A real MP4 with an end timestamp. Only the inferred signals are controlled.
    src = tmp_path / NAME
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=240x160:rate=10:duration=30",
            "-metadata",
            "creation_time=2025-12-14T15:00:30Z",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(src),
        ],
        check=True,
    )
    monkeypatch.setattr(processor.scene_runtime, "model_path", lambda _: None)
    monkeypatch.setattr(processor, "analyze_audio", lambda *a, **kw: rallies())
    monkeypatch.setattr(processor, "analyze_motion", lambda *a, **kw: MotionFeatures.empty())
    user = sign_in(server)
    headers, code = watch(server)
    assert approve(server, user, code).status_code == 204
    assert server.post(MARK, headers=headers, json={"occurred_at": START + 21}).status_code == 200
    filename = base64.b64encode(NAME.encode()).decode()
    upload = server.post(
        "/api/uploads",
        headers={
            "Tus-Resumable": "1.0.0",
            "Upload-Length": str(src.stat().st_size),
            "Upload-Metadata": f"filename {filename},filetype dmlkZW8vbXA0",
        },
    )
    assert upload.status_code == 201
    sent = server.patch(
        upload.headers["location"],
        content=src.read_bytes(),
        headers={
            "Tus-Resumable": "1.0.0",
            "Upload-Offset": "0",
            "Content-Type": "application/offset+octet-stream",
        },
    )
    job_url = "/api/jobs/" + sent.headers["upload-job-id"]
    for _ in range(300):
        job = server.get(job_url).json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)
    assert job["status"] == "completed", job["error"]
    report = server.get(job_url + "/files/analysis.json").json()
    assert report["garmin"]["markers"] == [
        {"offset": 20.75, "rally_end": 18.8, "status": "selected", "rank": 1}
    ]
    assert report["points"][1]["rank"] == 1
    reel = server.get(job_url + "/files/best_points_reel.mp4")
    assert reel.status_code == 200 and b"ftyp" in reel.content[:16]
