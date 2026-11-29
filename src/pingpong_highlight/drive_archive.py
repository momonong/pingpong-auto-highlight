from __future__ import annotations

import configparser
import hashlib
import json
import os
import re
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from pingpong_highlight.config import Settings
from pingpong_highlight.db import Database, UploadRecord

APP_DIRECTORY = "HighlightCraft"
ARCHIVE_DIRECTORY = "原始影片"
FOLDER_TYPE = "application/vnd.google-apps.folder"
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{5,160}")
CHANGED_DESTINATION = "The configured Drive destination is unavailable or has changed"


class DriveArchiveError(RuntimeError):
    pass


class DriveArchiveInterrupted(RuntimeError):
    pass


class DriveArchiver(Protocol):
    def archive(self, upload: UploadRecord, stop: threading.Event) -> str: ...


class RcloneDriveArchiver:
    def __init__(
        self,
        settings: Settings,
        *,
        runner: Callable[[list[str], threading.Event], bytes] | None = None,
    ) -> None:
        self.settings = settings
        self._run = runner or self._run_process

    def archive(self, upload: UploadRecord, stop: threading.Event) -> str:
        if upload.user_id != self.settings.drive_archive_owner_id or not upload.job_id:
            raise DriveArchiveError("The original does not belong to the Drive workspace owner")
        self._check_remote_config()
        local = self._source_path(upload)
        name = self._archive_name(upload)

        folder_id = self._check_private_destination(stop)
        checksums = self._checksums(local, stop)
        target = self._lookup_remote(folder_id, name, stop)
        if target is not None:
            return self._verified_file(target, upload.size, checksums)

        copy_error = None
        try:
            self._command(
                "copyto",
                str(local),
                self._target(name),
                "--immutable",
                "--checksum",
                "--drive-root-folder-id",
                folder_id,
                stop=stop,
            )
        except DriveArchiveError as error:
            # A network failure after the cloud commit can lose only its receipt.
            copy_error = error
        self._check_private_destination(stop)
        target = self._lookup_remote(folder_id, name, stop)
        if target is None:
            if copy_error is not None:
                raise copy_error
            raise DriveArchiveError("The original could not be verified in Google Drive")
        return self._verified_file(target, upload.size, checksums)

    def verify_destination(self) -> str:
        """Confirm the configured private folders and return the pinned Drive folder ID."""
        self._check_remote_config()
        return self._check_private_destination(threading.Event())

    def _check_remote_config(self) -> None:
        config = self.settings.drive_archive_rclone_config
        remote = self.settings.drive_archive_remote or ""
        if config is None:
            raise DriveArchiveError("Private Google Drive connector is unavailable")
        parser = configparser.ConfigParser(interpolation=None)
        try:
            mode = config.stat().st_mode
            if not stat.S_ISREG(mode) or (os.name == "posix" and stat.S_IMODE(mode) & 0o077):
                raise DriveArchiveError("The rclone configuration file must be private")
            with config.open(encoding="utf-8") as file:
                parser.read_file(file)
        except (OSError, UnicodeError, configparser.Error):
            raise DriveArchiveError("Private Google Drive connector is unavailable") from None
        if not parser.has_section(remote) or parser[remote].get("type") != "drive":
            raise DriveArchiveError("The archive requires a Google Drive rclone connector")
        account = parser[remote]
        if any(
            account.get(option, "").strip().casefold() not in {"", "false", "0"}
            for option in (
                "team_drive",
                "root_folder_id",
                "shared_with_me",
                "impersonate",
                "env_auth",
                "service_account_file",
                "service_account_credentials",
                "resource_key",
            )
        ):
            raise DriveArchiveError("The archive requires an individual My Drive connector")
        if account.get("scope", "").strip() not in {"drive", "drive.file"}:
            raise DriveArchiveError("The Google Drive connector needs private file write access")

    def _source_path(self, upload: UploadRecord) -> Path:
        try:
            local = upload.path.resolve(strict=True)
            if (
                local.parent == self.settings.uploads_dir.resolve()
                and local.is_file()
                and local.stat().st_size == upload.size
            ):
                return local
        except OSError:
            pass
        raise DriveArchiveError("The completed local original is unavailable")

    @staticmethod
    def _archive_name(upload: UploadRecord) -> str:
        basename = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", upload.filename)
        suffix = upload.path.suffix.lower()
        stem = Path(basename).stem[:68].strip(". ") or "video"
        return f"{stem} [{upload.id}]{suffix}"

    def _target(self, path: str) -> str:
        return f"{self.settings.drive_archive_remote}:{path}"

    @staticmethod
    def _checksums(local: Path, stop: threading.Event) -> tuple[str, str]:
        md5 = hashlib.md5(usedforsecurity=False)
        sha256 = hashlib.sha256()
        with local.open("rb") as file:
            while chunk := file.read(1024**2):
                if stop.is_set():
                    raise DriveArchiveInterrupted
                md5.update(chunk)
                sha256.update(chunk)
        return md5.hexdigest(), sha256.hexdigest()

    def _check_private_destination(self, stop: threading.Event) -> str:
        parent = self._lookup_remote("root", APP_DIRECTORY, stop)
        parent_id = self._verified_folder(parent)
        folder = self._lookup_remote(parent_id, ARCHIVE_DIRECTORY, stop)
        folder_id = self._verified_folder(folder)
        if folder_id != self.settings.drive_archive_folder_id:
            raise DriveArchiveError(
                "The private Drive destination does not match its configured ID"
            )
        return folder_id

    def _lookup_remote(
        self,
        parent_id: str,
        name: str,
        stop: threading.Event,
    ) -> dict[str, Any] | None:
        escaped = name.replace("\\", "\\\\").replace("'", "\\'")
        query = f"'{parent_id}' in parents and trashed = false and name = '{escaped}'"
        # Raw Drive file records retain an explicit ACL, including the owner.
        # lsjson normalizes metadata and can omit that ACL.
        raw = self._command("backend", "query", self._target(""), query, "--metadata", stop=stop)
        try:
            entries = json.loads(raw)
        except (UnicodeDecodeError, ValueError):
            raise DriveArchiveError("Google Drive metadata could not be verified") from None
        if entries is None or entries == []:
            return None
        if not isinstance(entries, list) or len(entries) != 1:
            raise DriveArchiveError("The Google Drive destination has ambiguous matching objects")
        entry = entries[0]
        if not isinstance(entry, dict) or entry.get("name") != name:
            raise DriveArchiveError("Google Drive metadata could not be verified")
        return entry

    def _check_private_object(self, entry: dict[str, Any]) -> None:
        owners = entry.get("owners")
        acl = entry.get("permissions")
        account = (self.settings.drive_archive_account_email or "").casefold()
        if not isinstance(owners, list) or len(owners) != 1:
            raise DriveArchiveError("The Google Drive owner could not be verified")
        owner = owners[0]
        if (
            not isinstance(owner, dict)
            or owner.get("me") is not True
            or str(owner.get("emailAddress", "")).casefold() != account
            or not owner.get("permissionId")
        ):
            raise DriveArchiveError("The Drive object belongs to a different Google account")
        if not isinstance(acl, list) or not acl:
            raise DriveArchiveError("Google Drive permissions could not be verified")
        permission = acl[0]
        if (
            len(acl) != 1
            or entry.get("shared") is True
            or not isinstance(permission, dict)
            or permission.get("type") != "user"
            or permission.get("role") != "owner"
            or permission.get("id") != owner["permissionId"]
            or ("permissionIds" in entry and entry["permissionIds"] != [owner["permissionId"]])
        ):
            raise DriveArchiveError("The configured Drive folder or object is shared")

    def _verified_folder(self, entry: dict[str, Any] | None) -> str:
        if entry is None or entry.get("mimeType") != FOLDER_TYPE:
            raise DriveArchiveError("The configured private HighlightCraft Drive folder is missing")
        self._check_private_object(entry)
        return self._verified_id(entry)

    @staticmethod
    def _verified_id(entry: dict[str, Any]) -> str:
        cloud_id = entry.get("id")
        if not isinstance(cloud_id, str) or not DRIVE_ID.fullmatch(cloud_id):
            raise DriveArchiveError("Google Drive did not return a verifiable object ID")
        return cloud_id

    def _verified_file(
        self,
        entry: dict[str, Any],
        size: int,
        checksums: tuple[str, str],
    ) -> str:
        self._check_private_object(entry)
        cloud_id = self._verified_id(entry)
        md5, sha256 = checksums
        if (
            str(entry.get("size")) != str(size)
            or entry.get("md5Checksum") != md5
            or (entry.get("sha256Checksum") and entry["sha256Checksum"] != sha256)
        ):
            raise DriveArchiveError("Google Drive did not confirm an identical original")
        return cloud_id

    def _command(self, *arguments: str, stop: threading.Event) -> bytes:
        if stop.is_set():
            raise DriveArchiveInterrupted
        return self._run(
            [
                "rclone",
                *arguments,
                "--config",
                str(self.settings.drive_archive_rclone_config),
                "--drive-skip-shortcuts",
                "--drive-auth-owner-only",
                "--retries",
                "1",
                "--low-level-retries",
                "5",
                "--contimeout",
                "30s",
                "--timeout",
                "5m",
                "--log-level",
                "ERROR",
            ],
            stop,
        )

    @staticmethod
    def _run_process(args: list[str], stop: threading.Event) -> bytes:
        # rclone environment overrides can silently replace the mounted remote configuration.
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.upper().startswith(("RCLONE_", "PINGPONG_"))
        }
        try:
            with subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=environment,
            ) as process:
                deadline = time.monotonic() + (48 * 3600 if args[1] == "copyto" else 180)
                while not stop.is_set() and time.monotonic() < deadline:
                    try:
                        output, _ = process.communicate(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        continue
                    if process.returncode != 0:
                        raise DriveArchiveError(
                            "Google Drive did not complete the archive operation"
                        )
                    return output
                process.kill()
                process.communicate()
                if stop.is_set():
                    raise DriveArchiveInterrupted
                raise DriveArchiveError("Google Drive archive operation timed out")
        except FileNotFoundError:
            raise DriveArchiveError(
                "The server does not have the required rclone command"
            ) from None
        except OSError:
            raise DriveArchiveError("The Google Drive connector could not start") from None


class DriveArchiveManager:
    def __init__(
        self,
        settings: Settings,
        database: Database,
        archiver: DriveArchiver | None = None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.binding = settings.drive_archive_binding
        self._archiver = archiver or RcloneDriveArchiver(settings)
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._active: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drive-archive")

    def start(self) -> None:
        for upload_id in self.database.recover_drive_archives(self.binding):
            self.enqueue(upload_id)

    def enqueue(self, upload_id: str) -> None:
        with self._lock:
            if self._stop.is_set() or upload_id in self._active:
                return
            archive = self.database.get_drive_archive(upload_id)
            if archive is None or archive.status != "queued":
                return
            if not self.binding or archive.binding != self.binding:
                self.database.finish_drive_archive(
                    upload_id,
                    error=CHANGED_DESTINATION,
                    expected_status="queued",
                )
                return
            self._active.add(upload_id)
            work = self._executor.submit(self._archive, upload_id)
            work.add_done_callback(lambda _: self._finished(upload_id))

    def _finished(self, upload_id: str) -> None:
        with self._lock:
            self._active.discard(upload_id)
        self.enqueue(upload_id)

    def _archive(self, upload_id: str) -> None:
        if not self.binding or self._stop.is_set():
            return
        if not self.database.claim_drive_archive(upload_id, binding=self.binding):
            return
        upload = self.database.get_upload(upload_id)
        owner = (
            self.database.get_user(upload.user_id)
            if upload is not None and upload.user_id
            else None
        )
        if (
            upload is None
            or owner is None
            or not owner.active
            or owner.id != self.settings.drive_archive_owner_id
        ):
            self.database.finish_drive_archive(
                upload_id, error="The configured workspace owner is unavailable"
            )
            return
        try:
            cloud_id = self._archiver.archive(upload, self._stop)
            if not DRIVE_ID.fullmatch(cloud_id):
                raise DriveArchiveError(
                    "Google Drive did not provide a verified original identifier"
                )
        except DriveArchiveInterrupted:
            return
        except DriveArchiveError as error:
            self.database.finish_drive_archive(upload_id, error=str(error))
        except Exception:
            self.database.finish_drive_archive(
                upload_id, error="The private Drive archive could not be completed"
            )
        else:
            self.database.finish_drive_archive(upload_id, file_id=cloud_id)

    def shutdown(self) -> None:
        with self._lock:
            self._stop.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
