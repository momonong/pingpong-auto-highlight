"""Verify HighlightCraft's production HTTPS upload, job outputs and private Drive readback."""

from __future__ import annotations

import argparse
import base64
import configparser
import getpass
import hashlib
import json
import math
import mimetypes
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote
from uuid import uuid4

import requests

BASE = "https://momonong.me/pingpong/"
PASSWORD_ENV = "HIGHLIGHTCRAFT_STUDIO_PASSWORD"
DRIVE_ENV = "PINGPONG_DRIVE_ARCHIVE_"
DRIVE_KEYS = ("OWNER_ID", "REMOTE", "RCLONE_CONFIG", "ACCOUNT_EMAIL", "FOLDER_ID")
APP_ID = re.compile(r"[a-f0-9]{32}")
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{5,160}")
FOLDER_MIME = "application/vnd.google-apps.folder"
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{2,63}")
ALLOWED_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
SHA256 = re.compile(r"[a-f0-9]{64}")
TUS = {"Tus-Resumable": "1.0.0"}
COPY_LABELS = {"reel": ("highlight", ".mp4"), "analysis": ("analysis", ".json")}
BUFFER = 1024**2
SMOKE_SOURCE_SHA256 = "93bd996b374aabc3db887aeb162360d119e5a415188a0741f4d3ac745ccaa0c5"
SMOKE_WEIGHTS_SHA256 = "c1824e696aec64495eab1d44f5381b05367d5644dede8630c0be168238e8d17e"


class CheckError(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


def ensure(condition, message, code=1):
    if not condition:
        raise CheckError(message, code)


def valid_id(value, pattern=APP_ID):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def remaining(deadline, limit=None):
    seconds = deadline - time.monotonic()
    ensure(seconds > 0, "Deadline reached. Recheck the same checkpoint.", 3)
    return min(seconds, limit) if limit is not None else seconds


def private_file(file):
    info = os.fstat(file.fileno())
    ensure(
        stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
        "Private local files must be owned by the operator and restricted to mode 0600.",
        2,
    )


@contextmanager
def open_private(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, encoding="utf-8") as file:
        private_file(file)
        yield file


class Checkpoint:
    def __init__(self, path, state):
        self.path = path
        self.state = state

    def save(self, **updates):
        self.state.update(updates, updated_at=datetime.now(UTC).isoformat())
        with tempfile.NamedTemporaryFile(
            mode="w", dir=self.path.parent, encoding="utf-8", delete=False
        ) as file:
            temporary = Path(file.name)
            try:
                json.dump(self.state, file, indent=2, ensure_ascii=False, allow_nan=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
                os.replace(temporary, self.path)
                fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                temporary.unlink(missing_ok=True)


@contextmanager
def locked_checkpoint(path):
    import fcntl

    info = path.parent.lstat()
    ensure(
        stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
        "The checkpoint directory must be owned by the operator and private (chmod 700).",
        2,
    )
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+") as file:
        private_file(file)
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CheckError("The checkpoint is in use by another verifier.", 3) from None
        try:
            with open_private(path) as existing:
                state = json.load(existing)
        except FileNotFoundError:
            state = {}
        ensure(isinstance(state, dict), "The original checkpoint is invalid.", 2)
        yield Checkpoint(path, state)


def configured_password(path, *, prompt=False):
    if path is None:
        password = os.getenv(PASSWORD_ENV)
        if not password and prompt and sys.stdin.isatty():
            password = getpass.getpass("Studio 工作區密碼（輸入時不顯示）：")
    else:
        with open_private(path) as file:
            password = file.read(4097).removesuffix("\n").removesuffix("\r")
    ensure(
        isinstance(password, str) and 0 < len(password) <= 4096,
        f"Set {PASSWORD_ENV} or supply --password-file.",
        2,
    )
    return password


class DriveSettings(NamedTuple):
    owner_id: str
    remote: str
    rclone_config: Path
    account_email: str
    folder_id: str


def drive_settings(path):
    if path is None:
        fields = {key: os.getenv(DRIVE_ENV + key) for key in DRIVE_KEYS}
    else:
        fields = {}
        with open_private(path) as file:
            for entry in file:
                entry = entry.strip()
                if not entry or entry.startswith("#"):
                    continue
                name, sep, value = entry.partition("=")
                name = name.removeprefix(DRIVE_ENV) if name.startswith(DRIVE_ENV) else ""
                values = shlex.split(value, comments=True)
                ensure(
                    sep and name in DRIVE_KEYS and name not in fields and len(values) == 1,
                    "Invalid private Drive settings file.",
                    2,
                )
                fields[name] = values[0]
    ensure(
        all(fields.get(key) for key in DRIVE_KEYS),
        "Set all five PINGPONG_DRIVE_ARCHIVE_* variables or supply --drive-env.",
        2,
    )
    settings = DriveSettings(
        fields["OWNER_ID"],
        fields["REMOTE"],
        Path(fields["RCLONE_CONFIG"]).expanduser(),
        fields["ACCOUNT_EMAIL"].casefold(),
        fields["FOLDER_ID"],
    )
    ensure(
        valid_id(settings.owner_id)
        and valid_id(settings.folder_id, DRIVE_ID)
        and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,47}", settings.remote)
        and settings.rclone_config.is_absolute()
        and re.fullmatch(r"[^@\s]+@[^@\s]+", settings.account_email),
        "Invalid private Drive connector settings.",
        2,
    )
    config = configparser.ConfigParser(interpolation=None)
    with open_private(settings.rclone_config) as file:
        config.read_file(file)
    ensure(config.has_section(settings.remote), "The configured rclone remote is missing.", 2)
    remote = config[settings.remote]
    ensure(
        remote.get("type") == "drive"
        and remote.get("scope") in {"drive", "drive.file"}
        and all(
            remote.get(key, "").strip().casefold() in {"", "false", "0"}
            for key in (
                "team_drive",
                "root_folder_id",
                "shared_with_me",
                "impersonate",
                "env_auth",
                "service_account_file",
                "service_account_credentials",
                "resource_key",
                "client_credentials",
            )
        ),
        "Use the private individual My Drive remote configured for Studio archiving.",
        2,
    )
    ensure(
        not any(remote.get(key, "").strip() for key in ("auth_url", "token_url")),
        "The rclone remote must use Google's default OAuth endpoints.",
        2,
    )
    token = json.loads(remote.get("token", "{}"))
    ensure(
        isinstance(token, dict) and bool(token.get("refresh_token") or token.get("access_token")),
        "The private rclone remote has no authorized OAuth session.",
        2,
    )
    return settings


class Studio:
    def __init__(self, deadline):
        self.deadline = deadline
        self.session = requests.Session()
        self.anonymous = requests.Session()
        for session in (self.session, self.anonymous):
            session.trust_env = False
            session.headers["Accept-Encoding"] = "identity"

    @contextmanager
    def response(self, method, path, status, *, anonymous=False, **kwargs):
        session = self.anonymous if anonymous else self.session
        try:
            with session.request(
                method,
                BASE + path,
                allow_redirects=False,
                verify=True,
                stream=True,
                timeout=(remaining(self.deadline, 15), remaining(self.deadline, 60)),
                **kwargs,
            ) as response:
                if response.status_code != status:
                    # Keep response bodies, request URLs, cookies and exception internals private.
                    code = 2 if path == "api/auth/login" and response.status_code == 401 else 1
                    raise CheckError(
                        f"{method} {path.split('?', 1)[0]} returned HTTP "
                        f"{response.status_code}, expected {status}.",
                        code,
                    )
                yield response
        except requests.RequestException:
            raise CheckError(f"{method} {path.split('?', 1)[0]} transport failed.", 3) from None

    def read(self, response, limit):
        data = bytearray()
        for chunk in response.iter_content(BUFFER):
            remaining(self.deadline)
            ensure(len(data) + len(chunk) <= limit, "HTTPS response exceeds its expected size.")
            data.extend(chunk)
        return bytes(data)

    def get(self, path):
        with self.response("GET", path, 200) as response:
            result = json.loads(self.read(response, 32 * BUFFER))
            ensure(isinstance(result, dict), "Invalid HTTPS response object.")
            return result

    @contextmanager
    def login(self, username, password):
        try:
            with self.response(
                "POST", "api/auth/login", 200, json={"username": username, "password": password}
            ):
                pass
            yield
        finally:
            if self.session.cookies or "Cookie" in self.session.headers:
                with suppress(CheckError), self.response("POST", "api/auth/logout", 204):
                    pass
            self.session.close()
            self.anonymous.close()


def digests(path, deadline):
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as file:
        while data := file.read(BUFFER):
            remaining(deadline)
            md5.update(data)
            sha256.update(data)
            size += len(data)
    return {"bytes": size, "md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def source_stat(path):
    info = path.stat()
    ensure(
        stat.S_ISREG(info.st_mode) and path.suffix.lower() in ALLOWED_SUFFIXES,
        "Supply a local video in a Studio-supported format.",
        2,
    )
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def find_created_upload(site, state):
    uploads = site.get("api/uploads?scope=mine")["uploads"]
    jobs = site.get("api/jobs?scope=mine&limit=500")["jobs"]
    ids = {
        record[field]
        for records, field in ((uploads, "id"), (jobs, "upload_id"))
        for record in records
        if record.get("filename") == state["upload_name"] and valid_id(record.get(field))
    }
    ensure(len(ids) == 1, "Upload creation is unresolved. Keep this checkpoint and recheck.", 3)
    return ids.pop()


def upload_metadata(site, checkpoint):
    state = checkpoint.state
    metadata = site.get(f"api/uploads/{state['upload_id']}")
    ensure(
        metadata["id"] == state["upload_id"] and metadata["size"] == state["source"]["bytes"],
        "The original upload ID or source length differs.",
    )
    if state.get("upload_name"):
        ensure(metadata["filename"] == state["upload_name"], "The original upload name differs.")
    return metadata


def read_offset(site, path, size):
    with site.response("HEAD", path, 200, headers=TUS) as response:
        offset = int(response.headers["Upload-Offset"])
        ensure(
            int(response.headers["Upload-Length"]) == size and 0 <= offset <= size,
            "The TUS offset or upload length differs.",
        )
        return offset


def reconcile_patch(checkpoint, observed):
    patch = checkpoint.state["pending_patch"]
    ensure(
        observed == patch["end"],
        "The pending TUS chunk has no confirmed ending offset. Recheck the same checkpoint.",
        3,
    )
    checkpoint.save(pending_patch=None, offset=observed)


def upload(site, checkpoint, args, config, source_snapshot):
    state = checkpoint.state
    size = state["source"]["bytes"]
    if not state.get("upload_id"):
        if state.get("creation_attempted"):
            upload_id = find_created_upload(site, state)
        else:
            ensure(args.submit, "Use --submit to start a new production upload.", 2)
            mime = mimetypes.guess_type(state["upload_name"])[0] or "application/octet-stream"
            metadata = ",".join(
                f"{key} {base64.b64encode(value.encode()).decode()}"
                for key, value in (("filename", state["upload_name"]), ("filetype", mime))
            )
            checkpoint.save(creation_attempted=True)
            try:
                with site.response(
                    "POST",
                    "api/uploads",
                    201,
                    headers=TUS
                    | {
                        "Upload-Length": str(size),
                        "Upload-Metadata": metadata,
                    },
                ) as response:
                    location = response.headers.get("Location", "")
                    prefix = "/pingpong/api/uploads/"
                    path = location.removeprefix("https://momonong.me")
                    upload_id = path.removeprefix(prefix) if path.startswith(prefix) else ""
                    ensure(valid_id(upload_id), "Upload creation returned an invalid Location.", 3)
            except CheckError:
                upload_id = find_created_upload(site, state)
        checkpoint.save(upload_id=upload_id)
    ensure(valid_id(state["upload_id"]), "Invalid upload ID in checkpoint.", 2)
    metadata = upload_metadata(site, checkpoint)
    if not state.get("upload_name"):
        ensure(metadata["offset"] == size, "An adopted upload must already be complete.", 2)
        checkpoint.save(upload_name=metadata["filename"], offset=size)
    path = f"api/uploads/{state['upload_id']}"
    offset = read_offset(site, path, size)
    if state.get("pending_patch"):
        reconcile_patch(checkpoint, offset)
    ensure(offset == state.get("offset", 0), "TUS offset differs from the original checkpoint.", 3)
    with args.source.open("rb") as source:
        source.seek(offset)
        while offset < size:
            ensure(
                args.submit, "The upload is incomplete. Use --submit with the same checkpoint.", 3
            )
            ensure(
                source_stat(args.source) == source_snapshot, "Local source changed during upload."
            )
            data = source.read(min(config["chunk_size"], 8 * BUFFER, size - offset))
            ensure(data, "Local source was truncated during upload.")
            end = offset + len(data)
            digest = base64.b64encode(hashlib.sha256(data).digest()).decode()
            checkpoint.save(pending_patch={"start": offset, "end": end})
            try:
                with site.response(
                    "PATCH",
                    path,
                    204,
                    data=data,
                    headers=TUS
                    | {
                        "Content-Type": "application/offset+octet-stream",
                        "Upload-Offset": str(offset),
                        "Upload-Checksum": "sha256 " + digest,
                    },
                ) as response:
                    observed = int(response.headers["Upload-Offset"])
                    job_id = response.headers.get("Upload-Job-Id")
                    if job_id:
                        ensure(valid_id(job_id) and end == size, "Unexpected TUS job ID.")
                        checkpoint.save(job_id=job_id)
            except CheckError:
                observed = read_offset(site, path, size)
            reconcile_patch(checkpoint, observed)
            offset = end
    ensure(source_stat(args.source) == source_snapshot, "Local source changed during upload.")
    metadata = upload_metadata(site, checkpoint)
    job_id = metadata["job_id"]
    ensure(
        metadata["offset"] == size and valid_id(job_id) and state.get("job_id", job_id) == job_id,
        "The completed upload could not be tied to its original job.",
        3,
    )
    checkpoint.save(job_id=job_id, offset=size)


def completed_job(site, checkpoint, poll_seconds):
    state = checkpoint.state
    while True:
        job = site.get(f"api/jobs/{state['job_id']}")
        record = upload_metadata(site, checkpoint)
        ensure(
            job["id"] == record["job_id"] == state["job_id"]
            and job["upload_id"] == state["upload_id"]
            and record["offset"] == state["offset"]
            and job["filename"] == state["upload_name"]
            and job["user_id"] == state["user_id"]
            and job["source_type"] == "upload",
            "The job belongs to a different upload or account.",
        )
        archive = record["drive_archive"]
        ensure(isinstance(archive, dict), "No private original archive is bound to this upload.")
        ensure(job["status"] != "failed", "Studio processing failed.")
        ensure(archive["status"] != "failed", "The automatic original Drive archive failed.")
        if job["status"] == record["status"] == "completed" and archive["status"] == "archived":
            original_id = archive["drive_file_id"]
            ensure(valid_id(original_id, DRIVE_ID), "Invalid original Drive file ID.")
            ensure(
                state.get("original_drive_file_id", original_id) == original_id,
                "The job's archived original Drive file ID changed.",
            )
            checkpoint.save(
                job_status="completed",
                upload_status="completed",
                original_drive_file_id=original_id,
            )
            return job
        time.sleep(remaining(site.deadline, poll_seconds))


def verified_smoke_analysis(analysis):
    model = analysis.get("scene_model") or {}
    editing = analysis.get("editing") or {}
    pre = editing.get("clip_pre_roll_seconds")
    post = editing.get("clip_post_roll_seconds")
    ensure(
        analysis.get("algorithm_version") == "point-reel-v5.5-scene-cascade"
        and model.get("weights_sha256") == SMOKE_WEIGHTS_SHA256,
        "The completed job did not use the pinned V5.5 ranker.",
    )
    ensure(
        type(pre) in (int, float)
        and 2.5 <= pre <= 3.0
        and type(post) in (int, float)
        and math.isclose(post, 2.7),
        "The completed job did not use the reviewed 1.8.1 editing buffers.",
    )
    return {
        "algorithm_version": analysis["algorithm_version"],
        "weights_sha256": model["weights_sha256"],
        "target_pre_roll_seconds": pre,
        "target_post_roll_seconds": post,
    }


def site_results(site, checkpoint, job, directory, programs, *, studio_smoke=False):
    files = {}
    artifacts = job["result"]["files"]
    for kind, mime in (("reel", "video/mp4"), ("analysis", "application/json")):
        matches = [item["name"] for item in artifacts if item["kind"] == kind]
        ensure(
            len(matches) == 1
            and isinstance(matches[0], str)
            and re.fullmatch(r"[A-Za-z0-9_.-]+", matches[0])
            and matches[0].endswith(COPY_LABELS[kind][1]),
            f"Expected one downloadable {kind} in the completed job.",
        )
        name = matches[0]
        route = f"api/jobs/{job['id']}/files/{quote(name, safe='')}"
        with site.response("GET", route, 401, anonymous=True):
            pass
        with site.response("GET", route, 200) as response:
            ensure(
                response.headers.get("Content-Type", "").split(";", 1)[0] == mime,
                f"Unexpected HTTPS media type for {kind}.",
            )
            local = directory / name
            with local.open("wb") as file:
                for data in response.iter_content(BUFFER):
                    remaining(site.deadline)
                    file.write(data)
            content_length = response.headers.get("Content-Length")
        evidence = digests(local, site.deadline)
        ensure(
            evidence["bytes"] > 0
            and (content_length is None or int(content_length) == evidence["bytes"]),
            f"HTTPS download length differs for {kind}.",
        )
        files[kind] = (local, evidence, mime)
        if kind == "reel":
            end = min(evidence["bytes"] - 1, 4095)
            with site.response("GET", route, 206, headers={"Range": "bytes=0-4095"}) as response:
                content_range = response.headers.get("Content-Range")
                prefix = site.read(response, 4096)
            with local.open("rb") as file:
                ensure(
                    content_range == f"bytes 0-{end}/{evidence['bytes']}"
                    and len(prefix) == end + 1
                    and prefix == file.read(end + 1)
                    and b"ftyp" in prefix[:24],
                    "The reel range response does not match the downloaded MP4.",
                )
            checkpoint.save(reel_range={"status": 206, "content_range": content_range})
    analysis = json.loads(files["analysis"][0].read_bytes())
    count = analysis["summary"]["point_count"]
    ensure(
        analysis["source_name"] == checkpoint.state["upload_name"]
        and type(count) is int
        and count > 0,
        "Analysis source name or detected point count did not pass verification.",
    )
    model_evidence = verified_smoke_analysis(analysis) if studio_smoke else {}
    reel = str(files["reel"][0])
    # Keep decoding local even if an unexpected container references external media.
    report = run_process(
        [
            programs["ffprobe"],
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            "format=duration:stream=codec_type",
            "-of",
            "json",
            reel,
        ],
        site.deadline,
        30,
        "ffprobe",
    )
    probe = json.loads(report)
    duration = float(probe["format"]["duration"])
    ensure(
        math.isfinite(duration)
        and duration > 0
        and any(stream["codec_type"] == "video" for stream in probe["streams"]),
        "The downloaded reel does not contain a playable video stream.",
    )
    run_process(
        [
            programs["ffmpeg"],
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-i",
            reel,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-fps_mode",
            "passthrough",
            "-enc_time_base:v",
            "1:90000",
            "-f",
            "null",
            "-",
        ],
        site.deadline,
        120,
        "ffmpeg",
    )
    checkpoint.save(
        site_files={
            kind: evidence | {"name": local.name, "status": 200, "anonymous_status": 401}
            for kind, (local, evidence, _) in files.items()
        },
        analysis={"point_count": count, **model_evidence},
        reel_decode={"duration_seconds": duration, "fully_decoded": True},
    )
    return files


def run_process(command, deadline, limit, label):
    # Binaries inherit local runtime settings only. Do not pass shell credentials,
    # proxies or rclone environment overrides.
    environment = {
        key: os.environ[key] for key in ("HOME", "PATH", "LANG", "LC_ALL") if key in os.environ
    }
    try:
        return subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=remaining(deadline, limit),
            check=True,
            env=environment,
        ).stdout
    except subprocess.TimeoutExpired:
        raise CheckError(f"{label} timed out. Recheck the same checkpoint.", 3) from None
    except (subprocess.CalledProcessError, OSError):
        raise CheckError(f"{label} did not complete.") from None


class PrivateDrive:
    """Read the same personal Drive folder and ownership metadata as the server archiver."""

    def __init__(self, settings, executable, deadline):
        self.settings = settings
        self.executable = executable
        self.deadline = deadline

    def target(self, name=""):
        return f"{self.settings.remote}:{name}"

    def command(self, *args):
        return run_process(
            [
                self.executable,
                *args,
                "--config",
                str(self.settings.rclone_config),
                "--drive-skip-shortcuts",
                "--drive-auth-owner-only",
                "--retries",
                "1",
                "--low-level-retries",
                "5",
                "--contimeout",
                "15s",
                "--timeout",
                "60s",
                "--log-level",
                "ERROR",
            ],
            self.deadline,
            300,
            "Private Drive",
        )

    def lookup(self, folder, name):
        escaped = name.replace("\\", "\\\\").replace("'", "\\'")
        query = f"'{folder}' in parents and trashed = false and name = '{escaped}'"
        entries = json.loads(self.command("backend", "query", self.target(), query, "--metadata"))
        if entries is None or entries == []:
            return None
        ensure(
            isinstance(entries, list)
            and len(entries) == 1
            and isinstance(entries[0], dict)
            and entries[0].get("name") == name,
            "Drive returned ambiguous or invalid metadata for a private object.",
        )
        return entries[0]

    def owner_only_id(self, entry):
        ensure(entry is not None, "Expected Drive object was not found.")
        file_id = entry.get("id")
        owners, permissions = entry.get("owners"), entry.get("permissions")
        ensure(
            valid_id(file_id, DRIVE_ID)
            and isinstance(owners, list)
            and len(owners) == 1
            and isinstance(permissions, list)
            and len(permissions) == 1
            and entry.get("shared") is not True,
            "The Drive object ID, sole owner or private ACL did not verify.",
        )
        owner, permission = owners[0], permissions[0]
        permission_id = owner.get("permissionId")
        ensure(
            owner.get("me") is True
            and str(owner.get("emailAddress", "")).casefold() == self.settings.account_email
            and permission_id
            and permission.get("id") == permission_id
            and permission.get("type") == "user"
            and permission.get("role") == "owner"
            and entry.get("permissionIds", [permission_id]) == [permission_id],
            "The private Drive owner or sole-owner ACL differs.",
        )
        return file_id

    def verify_destination(self):
        parent = self.lookup("root", "HighlightCraft")
        parent_id = self.owner_only_id(parent)
        folder = self.lookup(parent_id, "原始影片")
        folder_id = self.owner_only_id(folder)
        ensure(
            parent.get("mimeType") == folder.get("mimeType") == FOLDER_MIME
            and folder.get("parents") == [parent_id]
            and folder_id == self.settings.folder_id,
            "The configured private Drive folder is missing or has changed.",
        )
        return folder_id

    def verify_file(self, entry, folder, expected_id, evidence, mime):
        file_id = self.owner_only_id(entry)
        metadata_sha256 = entry.get("sha256Checksum")
        ensure(
            (expected_id is None or file_id == expected_id)
            and entry.get("parents") == [folder]
            and entry.get("mimeType") == mime
            and str(entry.get("size")) == str(evidence["bytes"])
            and entry.get("md5Checksum") == evidence["md5"]
            and (not metadata_sha256 or metadata_sha256 == evidence["sha256"]),
            "A private Drive file ID, parent, media type, length or metadata checksum differs.",
        )
        return file_id


def drive_results(connector, checkpoint, args, files, directory, folder, deadline):
    state = checkpoint.state
    name = state["upload_name"]
    suffix = Path(name).suffix.lower()
    ensure(suffix in ALLOWED_SUFFIXES, "The original archive has an unsupported video extension.")
    basename = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name)
    stem = Path(basename).stem[:68].strip(". ") or "video"
    original_name = f"{stem} [{state['upload_id']}]{suffix}"
    original_mime = mimetypes.guess_type(original_name)[0] or "application/octet-stream"
    saved = state.get("drive", {}).copy()
    copies = state.get("copy_attempted", {}).copy()

    for kind in ("original", "reel", "analysis"):
        ensure(connector.verify_destination() == folder, "The private Drive destination changed.")
        if kind == "original":
            remote_name = original_name
            local, evidence, mime = args.source, state["source"], original_mime
            expected = state["original_drive_file_id"]
        else:
            label, extension = COPY_LABELS[kind]
            remote_name = f"HighlightCraft-production-e2e-{label} [{state['job_id']}]{extension}"
            local, evidence, mime = files[kind]
            expected = saved.get(kind, {}).get("file_id")
        entry = connector.lookup(folder, remote_name)
        if entry is None and kind != "original" and expected is None:
            ensure(not copies.get(kind), f"The prior Drive {kind} copy is unresolved. Recheck.", 3)
            ensure(
                args.archive_derived,
                f"The Drive {kind} needs the operator's explicit --archive-derived permission.",
                3,
            )
            copies[kind] = True
            checkpoint.save(copy_attempted=copies)
            # Reconcile object identity and content after an uncertain cloud commit.
            with suppress(CheckError):
                connector.command(
                    "copyto",
                    str(local),
                    connector.target(remote_name),
                    "--immutable",
                    "--checksum",
                    "--drive-root-folder-id",
                    folder,
                )
            ensure(
                connector.verify_destination() == folder, "The private Drive destination changed."
            )
            entry = connector.lookup(folder, remote_name)
            ensure(entry is not None, f"The Drive {kind} copy is unresolved. Recheck.", 3)
        file_id = connector.verify_file(entry, folder, expected, evidence, mime)
        ensure(
            file_id not in {v["file_id"] for k, v in saved.items() if k != kind},
            "Drive returned the same file ID for different artifacts.",
        )
        # Always hash the remotely downloaded bytes, even when Drive reports SHA-256 metadata.
        output = directory / f"drive-{kind}.download"
        connector.command(
            "backend",
            "copyid",
            connector.target(""),
            file_id,
            str(output),
            "--immutable",
        )
        contents = digests(output, deadline)
        output.unlink()
        ensure(
            contents == {key: evidence[key] for key in ("bytes", "md5", "sha256")},
            f"Downloaded Drive {kind} bytes do not match the source evidence.",
        )
        current = connector.lookup(folder, remote_name)
        connector.verify_file(current, folder, file_id, evidence, mime)
        saved[kind] = {
            "file_id": file_id,
            "parent_id": folder,
            "name": remote_name,
            "bytes": contents["bytes"],
            "metadata_md5": current["md5Checksum"],
            "metadata_sha256": current.get("sha256Checksum"),
            "download_md5": contents["md5"],
            "download_sha256": contents["sha256"],
            "sole_owner_acl": True,
        }
        checkpoint.save(drive=saved)
    ensure(connector.verify_destination() == folder, "The private Drive destination changed.")


def verify(args, password, settings, programs, checkpoint, source, snapshot, deadline):
    state = checkpoint.state
    ensure(
        not state
        or (
            state.get("schema") == 1
            and state.get("origin") == BASE
            and state.get("source") == source
            and valid_id(state.get("operation_id"))
            and state.get("folder_id") == settings.folder_id
            and state.get("user_id") == settings.owner_id
            and (not args.upload_id or args.upload_id == state.get("upload_id"))
        ),
        "Checkpoint origin, source, upload ID, account or Drive destination differs.",
        2,
    )
    ensure(
        state or args.submit or args.upload_id,
        "Provide an existing checkpoint, --submit, or an existing --upload-id.",
        2,
    )
    site = Studio(deadline)
    health = site.get("api/health")
    version = health["version"]
    ensure(
        health["status"] == "ok"
        and isinstance(version, str)
        and re.fullmatch(r"[A-Za-z0-9.+-]{1,64}", version)
        and (args.expected_version is None or args.expected_version == version),
        "Production health or expected version check failed.",
    )
    with site.response("GET", "api/jobs", 401, anonymous=True):
        pass
    connector = PrivateDrive(settings, programs["rclone"], deadline)
    with site.login(args.username, password):
        identity = site.get("api/auth/me")
        ensure(
            identity["id"] == settings.owner_id
            and identity["active"] is True
            and identity["username"] == args.username,
            "The Studio session differs from the explicitly configured archive-owner account.",
            2,
        )
        config = site.get("api/config")
        ensure(
            config["drive_archive_enabled"] is True
            and type(config["chunk_size"]) is int
            and config["chunk_size"] > 0
            and 0 < source["bytes"] <= config["max_upload_size"],
            "Studio does not accept this source length or user for private Drive archiving.",
            2,
        )
        folder = connector.verify_destination()
        if not state:
            operation_id = uuid4().hex
            source_stem = re.sub(r"[^\w.()\- ]+", "_", args.source.stem[:105])
            upload_name = f"e2e-{operation_id}-{source_stem}{args.source.suffix.lower()}"
            checkpoint.save(
                schema=1,
                operation_id=operation_id,
                origin=BASE,
                source=source,
                user_id=identity["id"],
                folder_id=folder,
                upload_id=args.upload_id,
                upload_name=None if args.upload_id else upload_name,
            )
        checkpoint.save(status="checking", version=version, anonymous_jobs_status=401, error=None)
        upload(site, checkpoint, args, config, snapshot)
        job = completed_job(site, checkpoint, args.poll_seconds)
        with tempfile.TemporaryDirectory(dir=checkpoint.path.parent) as temporary:
            directory = Path(temporary)
            files = site_results(
                site, checkpoint, job, directory, programs, studio_smoke=args.studio_181_smoke
            )
            drive_results(connector, checkpoint, args, files, directory, folder, deadline)
        checkpoint.save(status="verified")


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Exit codes: 0 verified, 1 check failed, 2 invalid input or missing authorization, "
            "3 pending/unknown. Reuse the same private checkpoint for every retry. "
            "A lost create/PATCH/Drive-copy response is reconciled without replaying the mutation."
        ),
    )
    parser.add_argument(
        "--username",
        default=os.getenv("HIGHLIGHTCRAFT_STUDIO_USERNAME"),
        help="Studio archive-owner login or HIGHLIGHTCRAFT_STUDIO_USERNAME",
    )
    parser.add_argument("--source", type=Path, help="Local original video")
    parser.add_argument("--checkpoint", type=Path, help="JSON path in a private directory")
    parser.add_argument(
        "--studio-181-smoke",
        action="store_true",
        help="Resume the 46-second acceptance run, verify V5.5 and archive all three artifacts.",
    )
    parser.add_argument(
        "--password-file", type=Path, help=f"Mode-0600 password file, otherwise {PASSWORD_ENV}"
    )
    parser.add_argument(
        "--drive-env", type=Path, help="Mode-0600 Drive settings file, otherwise environment"
    )
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument(
        "--submit", action="store_true", help="Start or continue the same TUS upload"
    )
    entry.add_argument("--upload-id", help="Attach to an already completed upload by exact ID")
    parser.add_argument(
        "--archive-derived",
        action="store_true",
        help="Permit immutable operator copies of missing reel/analysis into private Drive",
    )
    parser.add_argument("--expected-source-sha256", help="Pin the local source SHA-256")
    parser.add_argument("--expected-version", help="Pin the production health version")
    parser.add_argument(
        "--timeout", type=float, default=1800, help="Run deadline in seconds (default 1800)"
    )
    parser.add_argument(
        "--poll-seconds", type=float, default=5, help="Job poll interval (default 5)"
    )
    args = parser.parse_args(argv)
    if not args.username:
        parser.error("Supply --username or HIGHLIGHTCRAFT_STUDIO_USERNAME.")
    if args.studio_181_smoke:
        if args.expected_version not in (None, "1.8.1") or args.expected_source_sha256 not in (
            None,
            SMOKE_SOURCE_SHA256,
        ):
            parser.error("The Studio 1.8.1 smoke profile has a fixed version and recording.")
        acceptance = Path.home() / ".local/share/highlightcraft-studio/acceptance/1.8.1"
        args.source = args.source or acceptance / "source-46s.mp4"
        args.checkpoint = args.checkpoint or acceptance / "operation.json"
        if args.drive_env is None and not all(os.getenv(DRIVE_ENV + key) for key in DRIVE_KEYS):
            args.drive_env = Path.home() / ".config/highlightcraft-studio/drive.env"
        args.expected_source_sha256 = SMOKE_SOURCE_SHA256
        args.expected_version = "1.8.1"
        args.submit = not args.upload_id
        args.archive_derived = True
    if args.source is None or args.checkpoint is None:
        parser.error("Supply --source and --checkpoint or use --studio-181-smoke.")
    return args


def main(argv=None):
    args = parse_args(argv)
    checkpoint = None
    try:
        ensure(os.name == "posix", "Run this verifier on a POSIX workstation.", 2)
        ensure(
            USERNAME.fullmatch(args.username)
            and math.isfinite(args.timeout)
            and 0 < args.timeout <= 86400
            and math.isfinite(args.poll_seconds)
            and 0 < args.poll_seconds <= 60
            and (args.upload_id is None or valid_id(args.upload_id)),
            "Invalid username, timeout, poll interval or existing upload ID.",
            2,
        )
        deadline = time.monotonic() + args.timeout
        password = configured_password(args.password_file, prompt=args.studio_181_smoke)
        programs = {name: shutil.which(name) for name in ("rclone", "ffprobe", "ffmpeg")}
        ensure(
            all(programs.values()), "Install rclone, ffprobe and ffmpeg before running the CLI.", 2
        )
        args.source = args.source.expanduser().absolute()
        snapshot = source_stat(args.source)
        source = digests(args.source, deadline)
        ensure(source_stat(args.source) == snapshot, "Local source changed while hashing it.", 2)
        if args.expected_source_sha256 is not None:
            expected = args.expected_source_sha256.casefold()
            ensure(
                valid_id(expected, SHA256) and expected == source["sha256"],
                "The local source does not match the expected SHA-256.",
                2,
            )
        settings = drive_settings(args.drive_env)
        with locked_checkpoint(args.checkpoint.expanduser().absolute()) as checkpoint:
            try:
                verify(args, password, settings, programs, checkpoint, source, snapshot, deadline)
            except (
                CheckError,
                KeyboardInterrupt,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                OSError,
            ) as failure:
                failure = safe_error(failure, 1)
                if checkpoint.state.get("status") == "checking":
                    checkpoint.save(
                        status="pending" if failure.code == 3 else "failed", error=str(failure)
                    )
                raise failure from None
    except (CheckError, KeyboardInterrupt, ValueError, OSError, configparser.Error) as failure:
        failure = safe_error(failure, 2)
        print(f"Verification stopped. {failure}", file=sys.stderr)
        return failure.code
    print(f"Verified upload {checkpoint.state['upload_id']} and job {checkpoint.state['job_id']}.")
    return 0


def safe_error(failure, default_code):
    if isinstance(failure, CheckError):
        return failure
    if isinstance(failure, KeyboardInterrupt):
        return CheckError("Interrupted. Recheck the same checkpoint.", 3)
    return CheckError(
        "An input, checkpoint, response or output was invalid or unavailable.", default_code
    )


if __name__ == "__main__":
    raise SystemExit(main())
