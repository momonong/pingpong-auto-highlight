from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pingpong_highlight.auth import hash_password
from pingpong_highlight.config import Settings
from pingpong_highlight.db import Database, StateConflict, UploadRecord
from pingpong_highlight.drive_archive import (
    DriveArchiveError,
    DriveArchiveManager,
    RcloneDriveArchiver,
)
from pingpong_highlight.uploads import UploadStore
from pingpong_highlight.web import create_app

OWNER = "a" * 32
OTHER = "b" * 32
CLOUD_FOLDER = "test_folder_467"
PAYLOAD = b"offline archive fixture"
PASSWORD = secrets.token_urlsafe(24)
HEADERS = {"Tus-Resumable": "1.0.0"}


def archive_settings(tmp_path: Path, **changes) -> Settings:
    private = tmp_path / "rclone.conf"
    private.write_text("[archive]\ntype = drive\nscope = drive.file\n", encoding="utf-8")
    private.chmod(0o600)
    settings = dict(
        data_dir=tmp_path / "data",
        upload_token=secrets.token_urlsafe(24),
        drive_archive_owner_id=OWNER,
        drive_archive_remote="archive",
        drive_archive_rclone_config=private,
        drive_archive_account_email="fixture@example.invalid",
        drive_archive_folder_id=CLOUD_FOLDER,
        bootstrap_admin_password=PASSWORD,
        max_chunk_bytes=1024,
        download_min_free_bytes=0,
    )
    settings.update(changes)
    return Settings(**settings)


class OfflineArchiver:
    def __init__(self):
        self.calls = []
        self.failures = 1

    def archive(self, upload, stop: threading.Event) -> str:
        self.calls.append(upload.id)
        assert upload.user_id == OWNER
        assert upload.path.read_bytes() == PAYLOAD
        if self.failures:
            self.failures -= 1
            raise DriveArchiveError("Cloud provider temporarily unavailable")
        return "verified_archive_fixture_184"


class OfflineProcessor:
    def run(self, source, out, *, progress, source_name):
        assert source.read_bytes() == PAYLOAD
        out.mkdir(parents=True)
        return {"files": []}


def login(client: TestClient, user: str) -> None:
    response = client.post("/api/auth/login", json={"username": user, "password": PASSWORD})
    assert response.status_code == 200


def upload(client: TestClient) -> tuple[str, str]:
    filename = base64.b64encode(b"original.mp4").decode()
    response = client.post(
        "/api/uploads",
        headers=HEADERS
        | {"Upload-Length": str(len(PAYLOAD)), "Upload-Metadata": f"filename {filename}"},
    )
    assert response.status_code == 201
    location = response.headers["Location"]
    response = client.patch(
        location,
        headers=HEADERS | {"Upload-Offset": "0", "Content-Type": "application/offset+octet-stream"},
        content=PAYLOAD,
    )
    assert response.status_code == 204
    return location, response.headers["Upload-Job-Id"]


def wait_until(read, accept):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = read()
        if accept(result):
            return result
        time.sleep(0.01)
    raise AssertionError("Expected durable state was not reached")


def test_owner_archive_failure_and_retry_are_independent_of_processing(tmp_path: Path) -> None:
    fake = OfflineArchiver()
    settings = archive_settings(tmp_path)
    app = create_app(settings, processor=OfflineProcessor(), drive_archiver=fake)
    for user_id, name in ((OWNER, "owner-account"), (OTHER, "other-account")):
        app.state.database.create_user(
            name,
            hash_password(PASSWORD),
            user_id=user_id,
            role="user",
        )

    with TestClient(app) as client:
        login(client, "owner-account")
        assert client.get("/api/config").json()["drive_archive_enabled"] is True
        location, job_id = upload(client)
        pending = wait_until(
            lambda: client.get(location).json()["drive_archive"],
            lambda item: item is not None and item["status"] == "failed",
        )
        assert pending["drive_file_id"] is None
        assert "web_view_link" not in pending and "filename" not in pending
        local_job = wait_until(
            lambda: client.get(f"/api/jobs/{job_id}").json(),
            lambda job: job["status"] == "completed",
        )
        assert local_job["drive_archive"]["status"] == "failed"
        assert pending["attempts"] == 1
        assert client.get(f"/api/jobs/{job_id}/source").status_code == 200

        login(client, "other-account")
        assert client.get("/api/config").json()["drive_archive_enabled"] is False
        assert client.post(f"{location}/drive-archive/retry").status_code == 404
        other_location, _ = upload(client)
        assert client.get(other_location).json()["drive_archive"] is None

        login(client, "admin")
        assert client.get(location).json()["drive_archive"] is None
        assert client.get(f"/api/jobs/{job_id}").json()["drive_archive"] is None
        assert client.post(f"{location}/drive-archive/retry").status_code == 404

        login(client, "owner-account")
        assert client.post(f"{location}/drive-archive/retry").status_code == 202
        receipt = wait_until(
            lambda: client.get(location).json()["drive_archive"],
            lambda item: item["status"] == "archived",
        )
        assert receipt["drive_file_id"] == "verified_archive_fixture_184"
        assert receipt["filename"] == f"original [{location.rsplit('/', 1)[-1]}].mp4"
        assert receipt["web_view_link"] == "https://drive.google.com/file/d/verified_archive_fixture_184/view"
        login(client, "admin")
        assert client.get(location).json()["drive_archive"] is None
        assert client.get(f"/api/jobs/{job_id}").json()["drive_archive"] is None
        login(client, "owner-account")
        assert receipt["attempts"] == 2
        assert receipt == next(
            job["drive_archive"]
            for job in client.get("/api/jobs?scope=mine").json()["jobs"]
            if job["id"] == job_id
        )
        assert client.post(f"{location}/drive-archive/retry").status_code == 202
        assert len(fake.calls) == 2


class StubRclone:
    def __init__(self, checksum: str):
        self.checksum = checksum
        self.shared = False
        self.sparse_acl = False
        self.lose_copy_receipt = True
        self.remote_file = None
        self.writes = []

    def _entry(self, name: str, *, object_id: str, mime: str) -> dict:
        owner = {"me": True, "emailAddress": "fixture@example.invalid", "permissionId": "1234"}
        acl = [{"id": "1234", "type": "user", "role": "owner"}]
        if self.shared:
            acl.append({"id": "anyone", "type": "anyone", "role": "reader"})
        entry = {"id": object_id, "name": name, "mimeType": mime, "owners": [owner]}
        if not self.sparse_acl:
            entry["permissions"] = acl
        return entry

    def run(self, args: list[str], stop: threading.Event) -> bytes:
        if args[1] == "copyto":
            self.writes.append(args)
            name = args[3].split(":", 1)[1]
            self.remote_file = self._entry(
                name,
                object_id="archived_fixture_175",
                mime="video/mp4",
            ) | {"size": str(len(PAYLOAD)), "md5Checksum": self.checksum}
            if self.lose_copy_receipt:
                self.lose_copy_receipt = False
                raise DriveArchiveError("The connection was interrupted after the fixture copy")
            return b""
        assert args[1:4] == ["backend", "query", "archive:"]
        assert "--metadata" in args
        query = args[4]
        if query.endswith("name = 'HighlightCraft'"):
            return json.dumps(
                [
                    self._entry(
                        "HighlightCraft",
                        object_id="parent_fixture_42",
                        mime="application/vnd.google-apps.folder",
                    )
                ]
            ).encode()
        if query.endswith("name = '原始影片'"):
            return json.dumps(
                [
                    self._entry(
                        "原始影片",
                        object_id=CLOUD_FOLDER,
                        mime="application/vnd.google-apps.folder",
                    )
                ]
            ).encode()
        return json.dumps([self.remote_file] if self.remote_file else None).encode()


def test_rclone_retries_confirm_existing_copy_and_refuses_shared_folder(tmp_path: Path) -> None:
    settings = archive_settings(tmp_path)
    settings.ensure_directories()
    upload_id = "c" * 32
    local = settings.uploads_dir / f"{upload_id}.mp4"
    local.write_bytes(PAYLOAD)
    upload = UploadRecord(
        upload_id,
        "match.mp4",
        len(PAYLOAD),
        len(PAYLOAD),
        "video/mp4",
        "queued",
        local,
        "fixture-job",
        "now",
        "now",
        OWNER,
    )
    fake = StubRclone(hashlib.md5(PAYLOAD, usedforsecurity=False).hexdigest())
    archiver = RcloneDriveArchiver(settings, runner=fake.run)
    fake.shared = True
    with pytest.raises(DriveArchiveError):
        archiver.archive(upload, threading.Event())
    assert not fake.writes

    fake.shared = False
    fake.sparse_acl = True
    with pytest.raises(DriveArchiveError, match="permissions"):
        archiver.verify_destination()
    assert not fake.writes
    fake.sparse_acl = False
    assert archiver.verify_destination() == CLOUD_FOLDER
    assert archiver.archive(upload, threading.Event()) == "archived_fixture_175"
    assert archiver.archive(upload, threading.Event()) == "archived_fixture_175"
    (command,) = fake.writes
    assert "--immutable" in command
    assert "--checksum" in command
    assert "--drive-root-folder-id" in command
    assert local.read_bytes() == PAYLOAD


def test_archive_settings_are_opt_in_and_complete(tmp_path: Path) -> None:
    assert Settings(data_dir=tmp_path, upload_token="test").drive_archive_binding is None
    with pytest.raises(ValueError, match="complete"):
        Settings(data_dir=tmp_path, upload_token="test", drive_archive_owner_id=OWNER)


def test_restart_recovers_a_committed_archive_and_protects_the_active_source(
    tmp_path: Path,
) -> None:
    settings = archive_settings(tmp_path)
    binding = settings.drive_archive_binding
    assert binding is not None
    settings.ensure_directories()
    database = Database(settings.database_path)
    database.create_user("owner-account", hash_password(PASSWORD), user_id=OWNER)
    original = UploadStore(settings, database).create(
        "fixture.mp4",
        len(PAYLOAD),
        "video/mp4",
        user_id=OWNER,
        drive_archive_binding=binding,
    )
    assert database.get_drive_archive(original.id) is None
    UploadStore.part_path(original).write_bytes(PAYLOAD)
    # Simulate the last bytes reaching disk just before the app was interrupted.
    UploadStore(settings, database).reconcile()
    persisted = database.get_upload(original.id)
    assert persisted is not None and persisted.job_id is not None
    assert database.claim_drive_archive(original.id, binding=binding)
    with pytest.raises(StateConflict, match="being archived"):
        database.delete_job(persisted.job_id)

    fake = OfflineArchiver()
    fake.failures = 0
    restarted = Database(settings.database_path)
    manager = DriveArchiveManager(settings, restarted, fake)
    try:
        manager.start()
        receipt = wait_until(
            lambda: restarted.get_drive_archive(persisted.id),
            lambda row: row is not None and row.status == "archived",
        )
        assert receipt.attempts == 2
        assert restarted.get_job(persisted.job_id).status == "queued"
        assert persisted.path.read_bytes() == PAYLOAD
        assert fake.calls == [persisted.id]
    finally:
        manager.shutdown()
