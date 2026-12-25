import secrets
import subprocess
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from pingpong_highlight.auth import hash_session_token
from pingpong_highlight.config import Settings
from pingpong_highlight.pipeline import processor
from pingpong_highlight.pipeline.models import (
    AudioFeatures,
    MotionFeatures,
    Point,
    PointCandidate,
    PointDetection,
)
from pingpong_highlight.web import create_app


@pytest.fixture
def owner(tmp_path):
    settings = Settings(data_dir=tmp_path / "workspace", upload_token=secrets.token_urlsafe())
    app = create_app(settings)
    db = app.state.database
    with TestClient(app) as client:
        for name in ["owner", "other"]:
            user = db.create_user(name, "unused")
            db.create_session(
                user.id, hash_session_token(name), datetime.now(UTC) + timedelta(hours=1)
            )
        client.cookies.set(settings.session_cookie_name, "owner")
        yield client


def version(sheet):
    return {k: sheet[k] for k in ("generation", "revision")}


def job_result(client, path):
    for _ in range(350):
        job = client.get(path).json()
        if job["status"] in ("completed", "failed"):
            assert job["status"] == "completed", job["error"]
            return job["result"]
        time.sleep(0.1)
    pytest.fail("worker timeout")


def test_review_first_upload_preview_and_confirm(owner, tmp_path, monkeypatch):
    src = tmp_path / "short.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=384x216:rate=30:duration=12",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            str(src),
        ],
        check=True,
    )
    monkeypatch.setattr(processor.scene_runtime, "model_path", lambda _: None)
    monkeypatch.setattr(processor, "analyze_audio", lambda *a, **kw: AudioFeatures.empty())
    monkeypatch.setattr(processor, "analyze_motion", lambda *a, **kw: MotionFeatures.empty())
    candidates = [
        PointCandidate(
            1, 2, 0.2, 4, 0.4, "test", selection="scene-filtered", scene_type="warm_up_drill"
        ),
        PointCandidate(7, 8, 0.9, 5, 0.5, "test", selection="selected", rank=1),
    ]
    detection = PointDetection(
        candidates,
        [Point(4, 10, 0.9, 5, 0.5, 1, "test", 7, 8)],
        0.8,
        [{"rally_end": 8, "rank": 1, "status": "selected"}],
    )
    monkeypatch.setattr(processor, "detect_points", lambda *a, **kw: detection)
    headers = {"Tus-Resumable": "1.0.0"}
    up = owner.post(
        "/api/uploads",
        headers=headers
        | {
            "Upload-Length": str(src.stat().st_size),
            "Upload-Metadata": "filename dGVzdC5tcDQ=,workflow cmV2aWV3",
        },
    )
    sent = owner.patch(
        up.headers["location"],
        content=src.read_bytes(),
        headers=headers | {"Upload-Offset": "0", "Content-Type": "application/offset+octet-stream"},
    )
    job = "/api/jobs/" + sent.headers["upload-job-id"]
    url = job + "/cuts"
    result = job_result(owner, job)
    assert result["points"] == [] and [f["name"] for f in result["files"]] == ["analysis.json"]
    assert owner.get(job).json()["candidate_count"] == 2
    sheet = owner.get(url).json()
    assert [r["decision"] for r in sheet["clips"]] == ["pending", "pending"]
    assert sheet["clips"][1]["garmin"] and sheet["clips"][1]["start_ms"] == 4000
    assert sheet["clips"][0]["model"]["scene"]["type"] == "warm_up_drill"
    assert owner.post(url + "/render", json=version(sheet)).status_code == 422
    preview = owner.get(
        url + "/preview",
        params={"generation": sheet["generation"], "start_ms": 200, "end_ms": 3200},
    )
    assert preview.status_code == 200 and preview.content[4:8] == b"ftyp"
    assert not list(owner.app.state.settings.work_dir.glob(".selected-reel-*"))

    def change(idx, a, b, state):
        return owner.post(
            url, json=version(sheet) | dict(id=idx, start_ms=a, end_ms=b, decision=state)
        )

    assert change("c1", 0, 12100, "keep").status_code == 422
    assert change("c2", 7200, 7000, "keep").status_code == 422
    assert change("invalid", 100, 1200, "reject").status_code == 422
    first = change("c2", 7100, 8500, "keep")
    assert change("c1", 1000, 2000, "keep").status_code == 409
    assert owner.post(url + "/render", json=version(sheet)).status_code == 409
    sheet = first.json()
    sheet = change(None, 4300, 5000, "reject").json()
    sheet = change("c1", 200, 2200, "keep").json()
    assert owner.get(url).json() == sheet
    confirmed = owner.post(url + "/render", json=version(sheet))
    assert confirmed.status_code == 202
    final = job_result(owner, job)
    assert [(p["start"], p["end"]) for p in final["points"]] == [(0.2, 2.2), (7.1, 8.5)]
    assert final["summary"]["reel_duration"] == pytest.approx(3.4, abs=0.09)
    assert owner.get(job + "/files/best_points_reel.mp4").content[4:8] == b"ftyp"
    assert owner.get(url).json() == sheet
    assert owner.post(url + "/render", json=version(sheet)).status_code == 409
    export = owner.get(url + "/export").json()
    assert export["exported_revision"] == 3
    assert [r["decision"] for r in export["clips"]] == ["keep", "reject", "keep"]
    assert export["clips"][2]["initial_start_ms"] == 4000
    owner.cookies.set(owner.app.state.settings.session_cookie_name, "other")
    assert owner.get(url).status_code == 404
    assert owner.get(url + "/export").status_code == 404
    assert change("c1", 200, 2200, "keep").status_code == 404
    assert owner.post(url + "/render", json=version(sheet)).status_code == 404


def test_old_job_review_retains_every_proposal_and_resets_when_analysis_changes(owner):
    db = owner.app.state.database
    path = owner.app.state.settings.uploads_dir / "old.mp4"
    path.touch()
    _, job = db.register_completed_upload(
        "existing", path.name, 0, "video/mp4", path, user_id=db.get_user_by_username("owner").id
    )
    assert db.claim_job(job.id)
    result = {
        "media": {"duration": 3000},
        "candidates": [
            {
                "rally_start": i * 28,
                "rally_end": i * 28 + 0.75,
                "selection": "below-score-threshold",
            }
            for i in range(97)
        ],
    }
    db.finish_job(job.id, result)
    url = f"/api/jobs/{job.id}/cuts"
    sheet = owner.get(url).json()
    assert len(sheet["clips"]) == 97
    edit = version(sheet) | dict(id="c97", start_ms=2680000, end_ms=2689000, decision="keep")
    assert owner.post(url, json=edit).status_code == 200
    assert owner.get(url).json()["clips"][95]["decision"] == "pending"
    db.finish_job(job.id, result | {"candidates": []})
    assert owner.post(url, json=edit).status_code == 409
    assert db.cut_review(job.id, sheet["generation"])["clips"][-1]["decision"] == "keep"
    empty = owner.get(url).json()
    assert owner.post(url, json=edit | version(empty) | {"id": None}).status_code == 200


def test_legacy_outputs_survive_resaves_and_failed_render(owner, monkeypatch):
    from pingpong_highlight import cuts

    db = owner.app.state.database
    settings = owner.app.state.settings
    source = settings.uploads_dir / "previous.mp4"
    source.write_bytes(b"source")
    _, job = db.register_completed_upload(
        "previous", source.name, 6, "video/mp4", source,
        user_id=db.get_user_by_username("owner").id,
    )
    assert db.claim_job(job.id)
    directory = settings.outputs_dir / job.id
    directory.mkdir()
    original = {
        "best_points_reel.mp4": b"original reel",
        "point_001_rank_01.mp4": b"original point",
        "analysis.json": b"{}",
    }
    for name, content in original.items():
        (directory / name).write_bytes(content)
    core = dict(rally_start=3.1, rally_end=3.9, selection="selected")
    result = {
        "media": {"duration": 9.8},
        "points": [core | dict(start=1.35, end=5.7)],
        "candidates": [core],
        "files": [
            {"name": name, "kind": kind}
            for name, kind in zip(original, ("reel", "point", "analysis"), strict=True)
        ],
    }
    db.finish_job(job.id, result)
    path = f"/api/jobs/{job.id}"
    endpoint = path + "/cuts"
    sheet = owner.get(endpoint).json()
    assert sheet["clips"][0]["initial_start_ms"] == 1350
    assert sheet["clips"][0]["decision"] == "pending"

    async def join(clips, dest):
        dest.write_bytes(clips[0].read_bytes())

    def clip(src, dest, start, end):
        assert src.read_bytes() == b"source"
        dest.write_bytes(f"clip {start} to {end}".encode())

    def fail(*args):
        raise RuntimeError("fixture export error")

    from types import SimpleNamespace

    info = SimpleNamespace(duration=2, width=640, height=480, fps=30)
    monkeypatch.setattr(cuts, "probe_media", lambda _: info)
    monkeypatch.setattr(cuts, "build_selected_reel", join)
    for index, export in enumerate((clip, fail, clip), 1):
        monkeypatch.setattr(cuts, "export_clip", export)
        edit = dict(id="c1", start_ms=1000 * index, end_ms=5500, decision="keep")
        response = owner.post(endpoint, json=version(sheet) | edit)
        assert response.status_code == 200
        sheet = response.json()
        assert owner.post(endpoint + "/render", json=version(sheet)).status_code == 202
        if export is fail:
            for _ in range(100):
                if owner.get(path).json()["status"] == "failed":
                    break
                time.sleep(0.02)
            else:
                pytest.fail("expected export failure")
            assert (directory / "best_points_reel.mp4").read_bytes() == b"clip 1.0 to 5.5"
        else:
            result = job_result(owner, path)
            assert result["cut_revision"] == index
            assert result["suggested_points"][0]["start"] == 1.35
            assert result["points"][0]["start"] == index
        assert owner.get(endpoint).json() == sheet
        for name, content in original.items():
            assert owner.get(path + "/files/auto_" + name).content == content
        assert not list(directory.glob("auto_auto_*"))
