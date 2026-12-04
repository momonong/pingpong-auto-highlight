import json
import shutil
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from pingpong_highlight.auth import hash_password
from pingpong_highlight.config import Settings
from pingpong_highlight.db import Database, StateConflict
from pingpong_highlight.publish_batch import Prepared, identity, publish, resolve_owner, sha
from pingpong_highlight.web import create_app

NAME = "PXL_20261129_030405000.mp4"
POINT = "point_001_rank_01.mp4"
REEL = "best_points_reel.mp4"
WEIGHTS = "c1824e696aec64495eab1d44f5381b05367d5644dede8630c0be168238e8d17e"


def receipt(tmp_path, *, empty=False):
    raw = tmp_path / "camera.mp4"
    raw.write_bytes(b"fixture original")
    folder = tmp_path / sha(raw)[:8]
    folder.mkdir()
    artifacts = []
    if not empty:
        for role, name in (("reel", REEL), ("point", POINT)):
            media = folder / name
            media.write_bytes(f"fixture {role} playback".encode())
            artifacts.append(
                dict(
                    file=name,
                    sha256=sha(media),
                    role=role,
                    bytes=media.stat().st_size,
                    complete_av_decode=True,
                )
            )
    files = [{"name": a["file"], "kind": a["role"]} for a in artifacts]
    files.append({"name": "analysis.json", "kind": "analysis"})
    result = dict(
        source_name=NAME,
        media={"path": NAME, "duration": 10.0},
        algorithm_version="point-reel-v5.5-scene-cascade",
        scene_model={"model_version": "v5.5-semantic-residual-scene-ranker-1"},
        summary={"point_count": int(not empty)},
        files=files,
        points=[] if empty else [{"rank": 1}],
    )
    analysis = folder / "analysis.json"
    analysis.write_text(json.dumps(result))
    artifacts.append(dict(file=analysis.name, sha256=sha(analysis), role="analysis"))
    data = dict(
        runtime={
            "studio_version": "1.8.2",
            "release_commit": "e10de21a8acdf38d27f6ee57fa5a3f291f62cf00",
            "model_weights_sha256": {"v5_5_scene_ranker.npz": WEIGHTS},
        },
        source={
            "source_name": NAME,
            "source_path": str(raw),
            "source_sha256": sha(raw),
            "capture_day": "20261129",
            "source_duration_seconds": 10.0,
        },
        summary=result["summary"],
        files=artifacts,
        algorithm_version=result["algorithm_version"],
        scene_model=result["scene_model"]["model_version"],
        formatted_reel=None if empty else REEL,
        status="studio-completed-with-no-selected-reel" if empty else "ready-for-mobile-owner",
    )
    path = folder / "receipt.json"
    path.write_text(json.dumps(data))
    return Prepared.read(path)


@pytest.fixture
def studio(tmp_path):
    root = tmp_path / "studio"
    settings = Settings(
        data_dir=root, upload_token="fixture", bootstrap_admin_password="fixture-only"
    )
    app = create_app(settings)
    db = app.state.database
    password = uuid.uuid4().hex
    for username in ("alice", "bob"):
        db.create_user(username, hash_password(password))
    owner = resolve_owner(root, owner_id=None, username="alice")
    return root, app, db, owner, password


def test_owner_playback_through_regular_session_and_nonowner_isolation(tmp_path, studio):
    root, app, db, owner, password = studio
    item = receipt(tmp_path)
    original = item.source.read_bytes()
    planned = publish(root, owner, item, apply=False)
    assert planned["action"] == "would-register"
    assert not list((root / "work").iterdir())
    assert db.list_jobs() == []
    job = publish(root, owner, item, apply=True)
    assert job["action"] == "registered" and job["job_id"] == planned["job_id"]
    assert publish(root, owner, item, apply=False)["action"] == "would-reuse"
    assert publish(root, owner, item, apply=True)["action"] == "reused"
    assert len(db.list_jobs()) == 1
    assert db.list_queued_jobs() == []
    with closing(sqlite3.connect(root / "state.sqlite3")) as conn:
        for table in ("drive_archives", "drive_imports", "sessions"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    route = "/api/jobs/" + job["job_id"]
    with TestClient(app) as client:
        assert client.get(route + "/files/" + REEL).status_code == 401
        for user in ("alice", "bob"):
            assert (
                client.post(
                    "/api/auth/login", json={"username": user, "password": password}
                ).status_code
                == 200
            )
            listed = client.get("/api/jobs").json()["jobs"]
            if user == "alice":
                assert [j["id"] for j in listed] == [job["job_id"]]
                details = client.get(route).json()
                assert details["status"] == "completed" and details["progress"] == 1
                assert details["result"]["recording_date"] == "2026-11-29"
                assert details["filename"] == NAME
                assert client.get(route + "/source").content == original
                for filename in item.artifacts:
                    assert (
                        client.get(route + "/files/" + filename).content
                        == (item.path.parent / filename).read_bytes()
                    )
                partial = client.get(route + "/files/" + REEL, headers={"Range": "bytes=1-4"})
                assert partial.status_code == 206
                assert partial.content == (item.path.parent / REEL).read_bytes()[1:5]
            else:
                assert listed == []
                for suffix in (
                    "",
                    "/source",
                    "/files/" + REEL,
                    "/files/" + POINT,
                    "/files/analysis.json",
                ):
                    assert client.get(route + suffix).status_code == 404
            assert client.post("/api/auth/logout").status_code == 204
    assert item.source.read_bytes() == original


def test_retry_after_files_installed_and_concurrent_publish(tmp_path, studio, monkeypatch):
    root, _, db, owner, _ = studio
    item = receipt(tmp_path)

    def interrupt(*args, **kwargs):
        raise InterruptedError("fixture transaction interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(Database, "register_completed_upload", interrupt)
        with pytest.raises(InterruptedError):
            publish(root, owner, item, apply=True)
    assert db.list_jobs() == []
    media = root / "outputs" / identity(owner, item.source_sha, "job") / REEL
    original_stat = media.stat()
    with ThreadPoolExecutor(2) as pool:
        jobs = list(pool.map(lambda _: publish(root, owner, item, apply=True), range(2)))
    assert sorted(j["action"] for j in jobs) == ["registered", "reused"]
    assert jobs[0]["job_id"] == jobs[1]["job_id"]
    assert len(db.list_jobs()) == 1
    assert media.stat().st_ino == original_stat.st_ino
    media.write_bytes(b"changed by another operation")
    with pytest.raises(StateConflict):
        publish(root, owner, item, apply=True)
    assert media.read_bytes() == b"changed by another operation"


def test_crash_after_commit_does_not_recreate_deleted_job(tmp_path, studio, monkeypatch):
    root, _, db, owner, _ = studio
    item = receipt(tmp_path)
    register = Database.register_completed_upload

    def fail_after_commit(*args, **kwargs):
        register(*args, **kwargs)
        raise InterruptedError("fixture crash before reporting the committed job")

    with monkeypatch.context() as patch:
        patch.setattr(Database, "register_completed_upload", fail_after_commit)
        with pytest.raises(InterruptedError):
            publish(root, owner, item, apply=True)
    [job] = db.list_jobs(user_id=owner)
    db.delete_job(job.id, user_id=owner)
    for apply in (False, True):
        with pytest.raises(StateConflict):
            publish(root, owner, item, apply=apply)
    assert not db.list_jobs()


def test_retry_after_partial_copy_keeps_complete_staging_files(tmp_path, studio):
    root, _, _, owner, _ = studio
    item = receipt(tmp_path)
    upload = identity(owner, item.source_sha, "upload")
    job = identity(owner, item.source_sha, "job")
    (root / "uploads" / ("." + upload + ".batch-partial")).write_bytes(b"incomplete")
    partial = root / "outputs" / ("." + job + ".batch-partial")
    partial.mkdir()
    shutil.copyfile(item.path.parent / REEL, partial / REEL)
    (partial / POINT).write_bytes(b"incomplete")
    kept = (partial / REEL).stat().st_ino
    assert publish(root, owner, item, apply=True)["job_id"] == job
    assert (root / "outputs" / job / REEL).stat().st_ino == kept
    assert not partial.exists()


def historical(root, owner, db, item, result):
    upload_id = uuid.uuid4().hex
    original = root / "uploads" / (upload_id + ".mp4")
    shutil.copyfile(item.source, original)
    _, job = db.register_completed_upload(
        upload_id, NAME, original.stat().st_size, "video/mp4", original, user_id=owner
    )
    assert db.claim_job(job.id)
    db.finish_job(job.id, result)
    out = root / "outputs" / job.id
    out.mkdir()
    for name in item.artifacts:
        shutil.copyfile(item.path.parent / name, out / name)
    return job.id


@pytest.mark.parametrize("same", [True, False])
def test_preserve_historical_result_and_user_deletion(tmp_path, studio, same):
    root, _, db, owner, _ = studio
    item = receipt(tmp_path)
    old = item.result if same else dict(item.result, warnings=["old algorithm"])
    old_id = historical(root, owner, db, item, old)
    job = publish(root, owner, item, apply=True)
    assert (old_id == job["job_id"]) is same
    assert (job["action"] == "reused") is same
    assert db.get_job(old_id).result == old
    assert len(db.list_jobs()) == (1 if same else 2)
    assert db.delete_job(job["job_id"], user_id=owner) is not None
    with pytest.raises(StateConflict):
        publish(root, owner, item, apply=True)


def test_empty_result_and_tampered_receipt(tmp_path, studio):
    root, _, db, owner, _ = studio
    item = receipt(tmp_path, empty=True)
    published = publish(root, owner, item, apply=True)
    assert not published["has_reel"]
    assert db.get_job(published["job_id"]).result["points"] == []
    raw = json.loads(item.path.read_bytes())
    raw["files"].append(dict(raw["files"][0], file="../private"))
    item.path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="role or filename"):
        Prepared.read(item.path)
    with pytest.raises(ValueError, match="missing or inactive"):
        resolve_owner(root, owner_id="missing", username=None)
