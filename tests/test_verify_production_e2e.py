from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import requests

SPEC = importlib.util.spec_from_file_location(
    "verify_production_e2e",
    Path(__file__).resolve().parents[1] / "tools" / "verify_production_e2e.py",
)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)

USER_ID = "a" * 32
UPLOAD_ID = "b" * 32
JOB_ID = "c" * 32
PASSWORD = "test-studio-credential"
DRIVE_CREDENTIAL = "test-drive-credential"
FOLDER = "private_folder"
SOURCE = b"recorded video bytes"
REEL = b"\x00\x00\x00\x18ftypisom" + b"reel" * 1100
DRIVE_IDS = {
    "original": "original_drive_id",
    "reel": "reel_drive_id",
    "analysis": "analysis_drive_id",
}


class Readback:
    def __init__(self):
        self.calls = []
        self.entries = {}
        self.downloaded = {}
        self.filename = ""
        self.offset = 0
        self.created = False
        self.create_lost = False
        self.patch_lost = False
        self.patch_committed = False
        self.bad_digest = False
        self.bad_id = False
        self.copy_lost = False
        self.version = "1.8.0"

    def send(self, session, request, **kwargs):
        url = urlsplit(request.url)
        assert (url.scheme, url.netloc) == ("https", "momonong.me")
        assert kwargs["verify"] is True and kwargs["proxies"] == {}
        assert kwargs["allow_redirects"] is False
        assert url.path.startswith("/pingpong/api/")
        path = url.path.removeprefix("/pingpong/")
        key = (request.method, path)
        self.calls.append(key)
        code, body, headers = 200, None, {}
        if path == "api/health":
            body = {"status": "ok", "version": self.version}
        elif path == "api/auth/login":
            assert json.loads(request.body) == {"username": "work-account", "password": PASSWORD}
            session.headers["Cookie"] = "fixture-session=private"
        elif path == "api/auth/me":
            body = {"id": USER_ID, "username": "work-account", "active": True, "role": "editor"}
        elif path == "api/auth/logout":
            code = 204
        elif request.method == "GET" and "Cookie" not in request.headers:
            code = 401
        elif path == "api/config":
            body = {"drive_archive_enabled": True, "max_upload_size": 10000, "chunk_size": 8}
        elif key == ("POST", "api/uploads"):
            assert request.headers["Tus-Resumable"] == "1.0.0"
            metadata = request.headers["Upload-Metadata"]
            self.filename = base64.b64decode(metadata.split(",")[0].split()[1]).decode()
            assert int(request.headers["Upload-Length"]) == len(SOURCE)
            if self.create_lost:
                raise requests.ConnectionError(PASSWORD)
            self.created = True
            code, headers = 201, {"Location": "/pingpong/api/uploads/" + UPLOAD_ID}
        elif path == "api/uploads":
            body = {"uploads": [self.upload_record()] if self.created else []}
        elif path == "api/jobs":
            body = {"jobs": []}
        elif path == f"api/uploads/{UPLOAD_ID}":
            if request.method == "PATCH":
                offset = int(request.headers["Upload-Offset"])
                assert offset == self.offset
                assert request.body == SOURCE[offset : offset + 8]
                digest = base64.b64encode(hashlib.sha256(request.body).digest()).decode()
                assert request.headers["Upload-Checksum"] == "sha256 " + digest
                if self.patch_lost and not self.patch_committed:
                    raise requests.ConnectionError(PASSWORD)
                self.offset += len(request.body)
                if self.patch_lost:
                    self.patch_lost = False
                    raise requests.ConnectionError(PASSWORD)
                code, headers = 204, {"Upload-Offset": str(self.offset)}
            elif request.method == "HEAD":
                headers = {"Upload-Offset": str(self.offset), "Upload-Length": str(len(SOURCE))}
            else:
                body = self.upload_record()
        elif path == f"api/jobs/{JOB_ID}":
            body = {
                "id": JOB_ID,
                "upload_id": UPLOAD_ID,
                "status": "completed",
                "user_id": USER_ID,
                "filename": self.filename,
                "source_type": "upload",
                "result": {
                    "files": [
                        {"name": "analysis.json", "kind": "analysis"},
                        {"name": "best_points_reel.mp4", "kind": "reel"},
                    ]
                },
            }
        elif path.endswith("/best_points_reel.mp4"):
            headers = {"Content-Type": "video/mp4"}
            if request.headers.get("Range") == "bytes=0-4095":
                code, body = 206, REEL[:4096]
                headers["Content-Range"] = f"bytes 0-4095/{len(REEL)}"
            else:
                body = REEL
        elif path.endswith("/analysis.json"):
            headers = {"Content-Type": "application/json"}
            body = self.analysis()
        else:
            raise AssertionError(key)
        response = requests.Response()
        response.status_code, response.headers = (
            code,
            requests.structures.CaseInsensitiveDict(headers),
        )
        response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
        response._content_consumed = True
        response.url, response.request = request.url, request
        return response

    def upload_record(self):
        complete = self.offset == len(SOURCE)
        return {
            "id": UPLOAD_ID,
            "filename": self.filename,
            "size": len(SOURCE),
            "offset": self.offset,
            "job_id": JOB_ID if complete else None,
            "status": "completed" if complete else "uploading",
            "drive_archive": {"status": "archived", "drive_file_id": DRIVE_IDS["original"]},
        }

    def analysis(self):
        return {
            "source_name": self.filename,
            "summary": {"point_count": 2, "reel_duration": 10.154},
            "algorithm_version": "point-reel-v5",
        }

    @staticmethod
    def private():
        return {
            "owners": [{"me": True, "emailAddress": "owner@example.invalid", "permissionId": "p"}],
            "permissions": [{"type": "user", "role": "owner", "id": "p"}],
            "shared": False,
        }

    def run(self, args, **kwargs):
        assert kwargs["timeout"] > 0
        assert PASSWORD not in repr(kwargs)
        if Path(args[0]).name == "ffprobe":
            return SimpleNamespace(
                stdout=b'{"streams":[{"codec_type":"video"}],"format":{"duration":"10.154"}}'
            )
        if Path(args[0]).name == "ffmpeg":
            return SimpleNamespace(stdout=b"")
        assert Path(args[0]).name == "rclone"
        if args[1:3] == ["backend", "query"]:
            query = args[4]
            name = query.rsplit("name = '", 1)[1][:-1]
            if name in {"HighlightCraft", "原始影片"}:
                entry = {
                    "name": name,
                    "id": "parent_folder" if name == "HighlightCraft" else FOLDER,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": ["root_folder"] if name == "HighlightCraft" else ["parent_folder"],
                } | self.private()
            elif f" [{UPLOAD_ID}].mp4" in name:
                file_id = "wrong_drive_id" if self.bad_id else DRIVE_IDS["original"]
                entry = self.file_record(name, file_id, SOURCE, "video/mp4")
            else:
                entry = self.entries.get(name)
            return SimpleNamespace(stdout=json.dumps([entry] if entry else []).encode())
        if args[1] == "copyto":
            self.calls.append(("COPY", args[3]))
            if self.copy_lost:
                raise verifier.subprocess.TimeoutExpired(args, 5)
            _, name = args[3].split(":", 1)
            is_reel = name.endswith(".mp4")
            file_id = DRIVE_IDS["reel" if is_reel else "analysis"]
            mime = "video/mp4" if is_reel else "application/json"
            self.entries[name] = self.file_record(name, file_id, Path(args[2]).read_bytes(), mime)
            return SimpleNamespace(stdout=b"")
        if args[1:3] == ["backend", "copyid"]:
            Path(args[5]).write_bytes(self.downloaded[args[4]])
            return SimpleNamespace(stdout=b"")
        raise AssertionError(args[:3])

    def file_record(self, name, file_id, payload, mime):
        self.downloaded[file_id] = payload + b"broken" if self.bad_digest else payload
        return {
            "name": name,
            "id": file_id,
            "parents": [FOLDER],
            "mimeType": mime,
            "size": str(len(payload)),
            "md5Checksum": hashlib.md5(payload).hexdigest(),
        } | self.private()


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    offline = Readback()
    monkeypatch.setattr(
        requests.Session,
        "send",
        lambda session, request, **kw: offline.send(session, request, **kw),
    )
    monkeypatch.setattr("subprocess.run", offline.run)
    monkeypatch.setattr("shutil.which", lambda program: f"/usr/bin/{program}")
    monkeypatch.setenv("HIGHLIGHTCRAFT_STUDIO_PASSWORD", PASSWORD)
    config = tmp_path / "rclone.conf"
    config.write_text(
        "[archive]\ntype = drive\nscope = drive.file\n"
        "token = " + json.dumps({"access_token": DRIVE_CREDENTIAL}) + "\n"
    )
    config.chmod(0o600)
    for name, value in {
        "OWNER_ID": USER_ID,
        "REMOTE": "archive",
        "RCLONE_CONFIG": str(config),
        "ACCOUNT_EMAIL": "owner@example.invalid",
        "FOLDER_ID": FOLDER,
    }.items():
        monkeypatch.setenv("PINGPONG_DRIVE_ARCHIVE_" + name, value)
    source = tmp_path / "input chosen by operator.mp4"
    source.write_bytes(SOURCE)
    checkpoint = tmp_path / "operation.json"
    cli = ["--username", "work-account", "--source", str(source), "--checkpoint", str(checkpoint)]
    return offline, cli, checkpoint


def test_complete_operation_verifies_bytes_and_ids_then_rechecks_without_writes(scenario):
    offline, cli, checkpoint = scenario
    assert verifier.main([*cli, "--submit", "--archive-derived"]) == 0
    receipt = json.loads(checkpoint.read_text())
    assert receipt["status"] == "verified"
    assert receipt["upload_id"] == UPLOAD_ID and receipt["job_id"] == JOB_ID
    assert receipt["reel_range"]["status"] == 206 and receipt["analysis"]["point_count"] == 2
    assert receipt["site_files"]["reel"]["sha256"] == hashlib.sha256(REEL).hexdigest()
    assert receipt["drive"]["original"]["metadata_md5"] == hashlib.md5(SOURCE).hexdigest()
    assert receipt["drive"]["original"]["download_sha256"] == hashlib.sha256(SOURCE).hexdigest()
    assert {key: value["file_id"] for key, value in receipt["drive"].items()} == DRIVE_IDS
    assert all(
        secret not in checkpoint.read_text()
        for secret in (PASSWORD, DRIVE_CREDENTIAL, "fixture-session", "work-account")
    )
    offline.calls.clear()
    assert verifier.main(cli) == 0
    assert not any(method in {"PATCH", "COPY"} for method, _ in offline.calls)
    assert ("POST", "api/uploads") not in offline.calls
    assert ("GET", f"api/jobs/{JOB_ID}") in offline.calls


@pytest.mark.parametrize("defect", ["bad_digest", "bad_id"])
def test_drive_mismatches_fail_with_the_site_receipt_intact(scenario, defect):
    offline, cli, checkpoint = scenario
    setattr(offline, defect, True)
    assert verifier.main([*cli, "--submit", "--archive-derived"]) == 1
    receipt = json.loads(checkpoint.read_text())
    assert receipt["upload_id"] == UPLOAD_ID and receipt["job_id"] == JOB_ID
    assert receipt["status"] == "failed"
    assert not any(method == "COPY" for method, _ in offline.calls)


def test_lost_create_response_never_resubmits_an_unreconciled_post(scenario, capsys):
    offline, cli, checkpoint = scenario
    offline.create_lost = True
    for _ in range(2):
        assert verifier.main([*cli, "--submit", "--archive-derived"]) == 3
    assert offline.calls.count(("POST", "api/uploads")) == 1
    assert json.loads(checkpoint.read_text())["status"] == "pending"
    assert PASSWORD not in capsys.readouterr().err


def test_lost_patch_without_observed_offset_advance_does_not_replay(scenario):
    offline, cli, _ = scenario
    offline.patch_lost = True
    for _ in range(2):
        assert verifier.main([*cli, "--submit", "--archive-derived"]) == 3
    assert offline.calls.count(("PATCH", f"api/uploads/{UPLOAD_ID}")) == 1


def test_lost_patch_recovers_from_advanced_server_offset_without_replaying_it(scenario):
    offline, cli, _ = scenario
    offline.patch_lost = offline.patch_committed = True
    assert verifier.main([*cli, "--submit", "--archive-derived"]) == 0
    assert offline.calls.count(("PATCH", f"api/uploads/{UPLOAD_ID}")) == 3


def test_lost_derived_copy_does_not_repeat_without_a_drive_readback(scenario):
    offline, cli, _ = scenario
    offline.copy_lost = True
    for _ in range(2):
        assert verifier.main([*cli, "--submit", "--archive-derived"]) == 3
    assert [method for method, _ in offline.calls].count("COPY") == 1


def test_missing_password_fails_before_touching_network_or_checkpoint(scenario, monkeypatch):
    offline, cli, checkpoint = scenario
    monkeypatch.delenv("HIGHLIGHTCRAFT_STUDIO_PASSWORD")
    assert verifier.main([*cli, "--submit", "--archive-derived"]) == 2
    assert not offline.calls and not checkpoint.exists()


def test_46_second_profile_uses_a_stable_operation_and_pinned_source(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    args = verifier.parse_args(["--studio-181-smoke", "--username", "work-account"])
    assert (
        args.source
        == tmp_path / ".local/share/highlightcraft-studio/acceptance/1.8.1/source-46s.mp4"
    )
    assert args.checkpoint == args.source.parent / "operation.json"
    assert args.drive_env == tmp_path / ".config/highlightcraft-studio/drive.env"
    assert args.submit and args.archive_derived
    assert args.expected_version == "1.8.1"
    assert (
        args.expected_source_sha256
        == "93bd996b374aabc3db887aeb162360d119e5a415188a0741f4d3ac745ccaa0c5"
    )


def test_46_second_profile_rejects_wrong_input_before_site_or_drive_access(scenario):
    offline, cli, checkpoint = scenario
    assert verifier.main([*cli, "--studio-181-smoke"]) == 2
    assert offline.calls == [] and not checkpoint.exists()


@pytest.mark.parametrize("field", ["algorithm", "weights", "buffers", "success"])
def test_production_smoke_requires_the_frozen_ranker_and_reviewed_editing(field):
    data = {
        "algorithm_version": "point-reel-v5.5-scene-cascade",
        "scene_model": {
            "weights_sha256": "c1824e696aec64495eab1d44f5381b05367d5644dede8630c0be168238e8d17e",
        },
        "editing": {"clip_pre_roll_seconds": 3.0, "clip_post_roll_seconds": 2.7},
    }
    if field == "algorithm":
        data["algorithm_version"] = "point-reel-v5.1-scene-cascade"
    if field == "weights":
        data["scene_model"]["weights_sha256"] = "0" * 64
    if field == "buffers":
        data["editing"]["clip_pre_roll_seconds"] = 1.5
    if field == "success":
        assert (
            verifier.verified_smoke_analysis(data)["weights_sha256"]
            == data["scene_model"]["weights_sha256"]
        )
    else:
        with pytest.raises(verifier.CheckError):
            verifier.verified_smoke_analysis(data)


@pytest.mark.parametrize("matching_weights", [True, False])
def test_smoke_profile_checks_the_actual_job_before_archiving(
    scenario, monkeypatch, matching_weights
):
    offline, cli, checkpoint = scenario
    offline.version = "1.8.1"
    monkeypatch.setattr(verifier, "SMOKE_SOURCE_SHA256", hashlib.sha256(SOURCE).hexdigest())
    analysis = offline.analysis
    monkeypatch.setattr(
        offline,
        "analysis",
        lambda: {
            **analysis(),
            "algorithm_version": "point-reel-v5.5-scene-cascade",
            "scene_model": {
                "weights_sha256": verifier.SMOKE_WEIGHTS_SHA256 if matching_weights else "0" * 64
            },
            "editing": {"clip_pre_roll_seconds": 3.0, "clip_post_roll_seconds": 2.7},
        },
    )
    assert verifier.main([*cli, "--studio-181-smoke"]) == (0 if matching_weights else 1)
    receipt = json.loads(checkpoint.read_text())
    if matching_weights:
        assert receipt["analysis"]["weights_sha256"] == verifier.SMOKE_WEIGHTS_SHA256
        assert set(receipt["drive"]) == set(DRIVE_IDS)
    else:
        assert DRIVE_IDS["analysis"] not in offline.downloaded
        assert DRIVE_IDS["reel"] not in offline.downloaded


def test_recheck_rejects_rebound_original_drive_id(scenario, monkeypatch):
    _, cli, checkpoint = scenario
    assert verifier.main([*cli, "--submit", "--archive-derived"]) == 0
    monkeypatch.setitem(DRIVE_IDS, "original", "replacement_original_id")
    assert verifier.main(cli) == 1
    receipt = json.loads(checkpoint.read_text())
    assert receipt["original_drive_file_id"] == "original_drive_id"


def test_attach_existing_completed_upload_does_not_resubmit(scenario):
    offline, cli, checkpoint = scenario
    assert verifier.main([*cli, "--submit", "--archive-derived"]) == 0
    offline.calls.clear()
    adopted = checkpoint.with_name("adopted.json")
    cli[-1] = str(adopted)
    assert verifier.main([*cli, "--upload-id", UPLOAD_ID]) == 0
    receipt = json.loads(adopted.read_text())
    assert receipt["upload_id"] == UPLOAD_ID and receipt["job_id"] == JOB_ID
    assert ("POST", "api/uploads") not in offline.calls
    assert not any(method in {"PATCH", "COPY"} for method, _ in offline.calls)
