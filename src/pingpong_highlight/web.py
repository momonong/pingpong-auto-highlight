from __future__ import annotations

import base64
import hashlib
import ipaddress
import logging
import math
import mimetypes
import os
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from email.utils import formatdate
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import anyio
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from starlette._utils import get_route_path
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from pingpong_highlight import __version__, cuts
from pingpong_highlight.auth import (
    generate_session_token,
    hash_password,
    hash_session_token,
    normalize_username,
    verify_password,
)
from pingpong_highlight.cleanup import FilesystemCleanup
from pingpong_highlight.config import Settings
from pingpong_highlight.db import (
    AnnotationRecord,
    Database,
    DriveArchiveRecord,
    DriveImportRecord,
    JobRecord,
    StateConflict,
    UploadRecord,
    UserRecord,
)
from pingpong_highlight.deployment import AppStaticFiles, html_page
from pingpong_highlight.drive import (
    DriveDownloader,
    DriveImportError,
    DriveImportManager,
)
from pingpong_highlight.drive_archive import (
    DRIVE_ID,
    DriveArchiveManager,
    DriveArchiver,
    drive_archive_filename,
)
from pingpong_highlight.jobs import JobManager
from pingpong_highlight.phone_auth import PhoneChallenges, WaitingForApproval, parse_phone_key
from pingpong_highlight.pipeline.media import (
    MAX_SELECTED_REEL_BYTES,
    MediaError,
    SelectedReelTooLarge,
    build_selected_reel,
)
from pingpong_highlight.pipeline.processor import HighlightProcessor
from pingpong_highlight.source_display import source_display_metadata
from pingpong_highlight.uploads import UploadError, UploadStore

TUS_VERSION = "1.0.0"
MEDIA_CACHE_CONTROL = "private, no-store"
MEDIA_CHUNK_SIZE = 1024 * 1024
SESSION_COOKIE = "pingpong_session"
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 1024
LOGIN_WINDOW_SECONDS = 10.0
LOGIN_ATTEMPT_LIMIT = 10
SELECTED_REEL_BUILD_SECONDS = 90
SELECTED_REEL_SEND_SECONDS = 600
SELECTED_REEL_REQUEST_BYTES = 16 * 1024
SELECTED_REEL_CONCURRENCY = 2
SELECTED_REEL_TEMP_PREFIX = ".selected-reel-"
SELECTED_REEL_STALE_SECONDS = SELECTED_REEL_BUILD_SECONDS + SELECTED_REEL_SEND_SECONDS + 600
POINT_FILENAME = re.compile(
    r"(?:(?:point|highlight)_([0-9]+)_rank_[0-9]+|clip_([0-9]+))\.mp4",
    re.IGNORECASE,
)
logger = logging.getLogger(__name__)


class LoginRateLimiter:
    """Small in-process limiter that bounds expensive password verification work."""

    def __init__(
        self,
        *,
        window_seconds: float = LOGIN_WINDOW_SECONDS,
        attempt_limit: int = LOGIN_ATTEMPT_LIMIT,
    ) -> None:
        self.window_seconds = window_seconds
        self.attempt_limit = attempt_limit
        self._client_attempts: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def consume(self, client: str) -> int | None:
        """Reserve one attempt, or return the number of seconds before retry."""

        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            for key, attempts in list(self._client_attempts.items()):
                while attempts and attempts[0] <= cutoff:
                    attempts.popleft()
                if not attempts:
                    del self._client_attempts[key]

            attempts = self._client_attempts.setdefault(client, deque())
            if len(attempts) >= self.attempt_limit:
                return max(1, math.ceil(self.window_seconds - (now - attempts[0])))

            attempts.append(now)
        return None


def _login_client_address(request: Request, *, proxy_provider: str) -> str:
    direct = request.client.host if request.client is not None else "unknown"
    if proxy_provider == "none":
        return direct

    try:
        direct_address = ipaddress.ip_address(direct)
    except ValueError:
        return direct
    if not (direct_address.is_private or direct_address.is_loopback):
        return direct

    if proxy_provider == "cloudflare":
        forwarded = request.headers.get("CF-Connecting-IP", "").strip()
    elif proxy_provider == "ngrok":
        values = request.headers.get("X-Forwarded-For", "").split(",")
        forwarded = values[-1].strip() if values else ""
    else:
        return direct
    try:
        return str(ipaddress.ip_address(forwarded))
    except ValueError:
        return direct


async def _stream_file_range(path: Path, start: int, end: int) -> AsyncGenerator[bytes, None]:
    media_file = await anyio.open_file(path, "rb")
    try:
        await media_file.seek(start)
        remaining = end - start
        while remaining > 0:
            chunk = await media_file.read(min(MEDIA_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
    finally:
        with anyio.CancelScope(shield=True):
            await media_file.aclose()


def _parse_media_range(value: str, file_size: int) -> tuple[int, int]:
    try:
        units, requested = value.split("=", 1)
        if units.strip().lower() != "bytes" or "," in requested:
            raise ValueError
        start_value, separator, end_value = requested.strip().partition("-")
        if not separator:
            raise ValueError
        if start_value:
            start = int(start_value)
            end = min(int(end_value) + 1, file_size) if end_value else file_size
        else:
            suffix_length = int(end_value)
            if suffix_length <= 0:
                raise ValueError
            start = max(file_size - suffix_length, 0)
            end = file_size
        if start < 0 or start >= file_size or end <= start:
            raise ValueError
        return start, end
    except ValueError as exc:
        raise HTTPException(
            status_code=416,
            detail="Requested media range is not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        ) from exc


class MediaFileResponse(StreamingResponse):
    """Cancellation-aware byte-range response for large local media."""

    chunk_size = MEDIA_CHUNK_SIZE

    def __init__(
        self,
        path: Path,
        request: Request,
        *,
        media_type: str,
        filename: str | None = None,
    ) -> None:
        stat_result = path.stat()
        file_size = stat_result.st_size
        last_modified = formatdate(stat_result.st_mtime, usegmt=True)
        etag_value = f"{stat_result.st_mtime}-{file_size}"
        etag = f'"{hashlib.md5(etag_value.encode(), usedforsecurity=False).hexdigest()}"'
        headers = {
            "Accept-Ranges": "bytes",
            "Cache-Control": MEDIA_CACHE_CONTROL,
            "ETag": etag,
            "Last-Modified": last_modified,
        }
        if filename is not None:
            encoded_filename = quote(filename)
            if encoded_filename != filename:
                disposition = f"attachment; filename*=utf-8''{encoded_filename}"
            else:
                disposition = f'attachment; filename="{filename}"'
            headers["Content-Disposition"] = disposition

        start = 0
        end = file_size
        status_code = 200
        range_header = request.headers.get("range")
        if_range = request.headers.get("if-range")
        if range_header and (if_range is None or if_range in {etag, last_modified}):
            start, end = _parse_media_range(range_header, file_size)
            status_code = 206
            headers["Content-Range"] = f"bytes {start}-{end - 1}/{file_size}"
        headers["Content-Length"] = str(end - start)

        super().__init__(
            _stream_file_range(path, start, end),
            status_code=status_code,
            headers=headers,
            media_type=media_type,
        )


class SelectedReelResponse(StreamingResponse):
    def __init__(self, path: Path, release: Callable[[], None]) -> None:
        self._release = release
        size = path.stat().st_size
        self._chunks = _stream_file_range(path, 0, size)
        super().__init__(
            self._chunks,
            media_type="video/mp4",
            headers={
                "Cache-Control": MEDIA_CACHE_CONTROL,
                "Content-Length": str(size),
                "Content-Disposition": 'attachment; filename="selected_points_reel.mp4"',
            },
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            with anyio.move_on_after(SELECTED_REEL_SEND_SECONDS):
                await super().__call__(scope, receive, send)
        except ClientDisconnect:
            pass
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self._chunks.aclose()
            finally:
                self._release()


class SelectedReelRequest(BaseModel):
    filenames: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        min_length=1, max_length=100
    )


async def _selected_reel_request(request: Request) -> SelectedReelRequest:
    if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
        raise HTTPException(status_code=415, detail="A JSON selection is required")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > SELECTED_REEL_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="Selection request is too large")
        data.extend(chunk)
    try:
        selection = SelectedReelRequest.model_validate_json(data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="Select between 1 and 100 point files") from exc
    if len(selection.filenames) != len(set(selection.filenames)):
        raise HTTPException(status_code=422, detail="Select each point once")
    return selection


def _selected_clip_paths(job: JobRecord, outputs_dir: Path, filenames: list[str]) -> list[Path]:
    allowed = {
        item.get("name")
        for item in (job.result or {}).get("files", [])
        if item.get("kind") in {"point", "clip", None}
    }
    job_dir = outputs_dir.resolve() / job.id
    if job_dir.is_symlink():
        raise HTTPException(status_code=404, detail="Result file not found")

    ordered: dict[int, Path] = {}
    total_bytes = 0
    for filename in filenames:
        match = POINT_FILENAME.fullmatch(filename)
        if filename not in allowed or match is None:
            raise HTTPException(status_code=404, detail="Result point file not found")
        number = int(match[1] or match[2])
        if number < 1 or number in ordered:
            raise HTTPException(status_code=422, detail="Select each point once")
        path = job_dir / filename
        if path.is_symlink() or not path.is_file():
            raise HTTPException(status_code=404, detail="Result file not found")
        try:
            total_bytes += path.stat().st_size
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Result file not found") from exc
        if total_bytes > MAX_SELECTED_REEL_BYTES:
            raise HTTPException(status_code=413, detail="The selected clips exceed the size limit")
        ordered[number] = path
    return [ordered[number] for number in sorted(ordered)]


async def _watch_reel_disconnect(request: Request, scope: anyio.CancelScope) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    scope.cancel()


def _discard_stale_selected_reels(work_dir: Path) -> None:
    cutoff = time.time() - SELECTED_REEL_STALE_SECONDS
    for path in work_dir.glob(f"{SELECTED_REEL_TEMP_PREFIX}*"):
        try:
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode) and info.st_mtime < cutoff:
                shutil.rmtree(path)
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Could not remove stale selected reel directory %s", path.name)


class DriveImportRequest(BaseModel):
    review_first: bool = False
    url: str = Field(min_length=1, max_length=2048)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)


class PhoneStart(BaseModel):
    public_key: str = Field(min_length=1, max_length=192)
    mode: Literal["login", "link", "upgrade"]


class PhoneApproval(BaseModel):
    approval: str = Field(pattern=r"^[0-9a-f]{32}$")
    user_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class PhoneProof(BaseModel):
    challenge: str = Field(pattern=r"^[0-9a-f]{64}$")
    signature: str = Field(min_length=1, max_length=128)


class GarminApproval(BaseModel):
    user_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    code: str = Field(pattern=r"^[0-9]{8}$")


class ManualLap(BaseModel, extra="forbid"):
    occurred_at: int = Field(strict=True, ge=1_735_689_600, le=2_147_483_647)


def _watch_token_hash(request: Request) -> str:
    match = re.fullmatch(
        r"Bearer (hcw_[A-Za-z0-9_-]{43})", request.headers.get("Authorization", "")
    )
    if not match:
        raise HTTPException(401, "Watch authorization required")
    return hash_session_token(match[1])


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    display_name: str | None = Field(default=None, max_length=80)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH)
    role: Literal["admin", "user"] = "user"


class UpdateUserRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=80)
    password: str | None = Field(
        default=None,
        min_length=MIN_PASSWORD_LENGTH,
        max_length=MAX_PASSWORD_LENGTH,
    )
    role: Literal["admin", "user"] | None = None
    active: bool | None = None


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)
    new_password: str = Field(
        min_length=MIN_PASSWORD_LENGTH,
        max_length=MAX_PASSWORD_LENGTH,
    )


class AnnotationRequest(BaseModel):
    label: Literal["highlight", "exclude"] = "highlight"
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    note: str = Field(default="", max_length=300)


def _tus_headers(settings: Settings) -> dict[str, str]:
    return {
        "Tus-Resumable": TUS_VERSION,
        "Tus-Version": TUS_VERSION,
        "Tus-Extension": "creation,checksum,termination",
        "Tus-Checksum-Algorithm": "sha1,sha256",
        "Tus-Max-Size": str(settings.max_upload_bytes),
        "Cache-Control": "no-store",
    }


def _metadata(value: str | None) -> dict[str, str]:
    result: dict[str, str] = {}
    if not value:
        return result
    for item in value.split(","):
        key, separator, encoded = item.strip().partition(" ")
        if not key:
            continue
        if not separator:
            result[key] = ""
            continue
        try:
            result[key] = base64.b64decode(encoded, validate=True).decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise UploadError(400, f"Invalid Upload-Metadata value for {key}") from exc
    return result


def _user_payload(record: UserRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "username": record.username,
        "display_name": record.display_name,
        "role": record.role,
        "active": record.active,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def _upload_payload(
    record: UploadRecord,
    *,
    owner: UserRecord | None = None,
    drive_archive: DriveArchiveRecord | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": record.id,
        "filename": record.filename,
        "size": record.size,
        "offset": record.offset,
        "content_type": record.content_type,
        "status": record.status,
        "job_id": record.job_id,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "drive_archive": _drive_archive_payload(drive_archive, upload=record),
    }
    if owner is not None:
        payload["owner"] = _user_payload(owner)
    return payload


def _drive_archive_payload(
    record: DriveArchiveRecord | None, *, upload: UploadRecord | None,
) -> dict[str, Any] | None:
    if record is None:
        return None
    payload = {
        "status": record.status,
        "attempts": record.attempts,
        "error": record.error,
        "drive_file_id": record.drive_file_id,
        "updated_at": record.updated_at,
    }
    if (
        upload is not None
        and record.status == "archived"
        and record.drive_file_id
        and DRIVE_ID.fullmatch(record.drive_file_id)
    ):
        payload["filename"] = drive_archive_filename(upload)
        payload["web_view_link"] = f"https://drive.google.com/file/d/{record.drive_file_id}/view"
    return payload


def _result_download_name(file: dict[str, Any], source: dict[str, str | None]) -> str:
    filename = file["name"]
    if not filename.lower().endswith(".mp4"):
        return filename
    point = POINT_FILENAME.fullmatch(filename)
    if file.get("kind") == "reel" or filename == "best_points_reel.mp4":
        label = "整場精華"
    elif point and int(point[1] or point[2]) > 0:
        number = int(point[1] or point[2])
        label = f"第 {number} 球"
    elif file.get("kind") in {"point", "clip"}:
        label = "單球精華"
    else:
        return filename
    title = source["display_title"]
    if not title and source["recording_time"]:
        title = f"比賽錄影 {source['recording_time']}"
    title = re.sub(r'[\\/:*?"<>|]', "-", title or "比賽錄影")[:120].strip(" .") or "比賽錄影"
    return "_".join(part for part in (source["recording_date"], title, label) if part) + ".mp4"


def _job_payload(
    record: JobRecord,
    *,
    upload: UploadRecord | None = None,
    owner: UserRecord | None = None,
    source_type: str | None = None,
    root_path: str = "",
) -> dict[str, Any]:
    result = record.result
    display = source_display_metadata(upload.filename if upload is not None else None, result or {})
    if result:
        result = dict(result)
        result["files"] = [
            item
            | {
                "url": f"{root_path}/api/jobs/{record.id}/files/{quote(item['name'])}",
                "download_name": _result_download_name(item, display),
            }
            for item in result.get("files", [])
        ]
    payload: dict[str, Any] = {
        "id": record.id,
        "upload_id": record.upload_id,
        "status": record.status,
        "progress": record.progress,
        "stage": record.stage,
        "error": record.error,
        "result": result,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        **display,
    }
    if cuts.available(record):
        payload["candidate_count"] = len(result["candidates"])
    if upload is not None:
        payload["filename"] = upload.filename
        payload["source_name"] = upload.filename
        payload["user_id"] = upload.user_id
    if owner is not None:
        payload["owner"] = _user_payload(owner)
    if source_type is not None:
        payload["source_type"] = source_type
    return payload


def _drive_import_payload(
    record: DriveImportRecord,
    *,
    owner: UserRecord | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": record.id,
        "filename": record.filename,
        "size": record.size,
        "offset": record.offset,
        "status": record.status,
        "error": record.error,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }
    if owner is not None:
        payload["owner"] = _user_payload(owner)
    return payload


def _annotation_payload(record: AnnotationRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "label": record.label,
        "start": record.start,
        "end": record.end,
        "duration": round(record.end - record.start, 3),
        "note": record.note,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def _read_or_create_admin_password(settings: Settings) -> str:
    if settings.bootstrap_admin_password:
        if not MIN_PASSWORD_LENGTH <= len(settings.bootstrap_admin_password) <= MAX_PASSWORD_LENGTH:
            raise RuntimeError(
                f"Bootstrap admin password must be {MIN_PASSWORD_LENGTH}-"
                f"{MAX_PASSWORD_LENGTH} characters"
            )
        return settings.bootstrap_admin_password

    password_path = settings.data_dir / ".admin-password"
    try:
        password = password_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        password = ""
    if password:
        if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
            raise RuntimeError(
                f"Bootstrap password file must contain {MIN_PASSWORD_LENGTH}-"
                f"{MAX_PASSWORD_LENGTH} characters"
            )
        password_path.chmod(0o600)
        return password
    if password_path.exists():
        raise RuntimeError(f"Bootstrap password file is empty: {password_path}")

    password = secrets.token_urlsafe(18)
    try:
        descriptor = os.open(
            password_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        password = password_path.read_text(encoding="utf-8").strip()
        if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
            raise RuntimeError(f"Bootstrap password file is invalid: {password_path}") from None
        password_path.chmod(0o600)
        return password
    try:
        os.write(descriptor, f"{password}\n".encode())
    finally:
        os.close(descriptor)
    return password


def _ensure_bootstrap_admin(settings: Settings, database: Database) -> UserRecord:
    configured = database.get_user_by_username(settings.bootstrap_admin_username)
    active_admins = [
        user
        for user in database.list_users(limit=500, include_inactive=False)
        if user.role == "admin"
    ]
    if configured is not None and configured.active and configured.role == "admin":
        admin = configured
    elif active_admins:
        admin = active_admins[0]
    elif configured is not None:
        updated = database.update_user(configured.id, role="admin", active=True)
        assert updated is not None
        admin = updated
    else:
        password = _read_or_create_admin_password(settings)
        admin = database.create_user(
            settings.bootstrap_admin_username,
            hash_password(password),
            display_name="系統管理員",
            role="admin",
        )
    database.claim_unowned_data(admin.id)
    return admin


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _tree_usage(root: Path) -> tuple[int, int]:
    size = 0
    count = 0
    if not root.exists():
        return size, count
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            size += path.stat().st_size
            count += 1
        except FileNotFoundError:
            continue
    return size, count


async def _authorize_request(request: Request) -> UserRecord:
    database: Database = request.app.state.database
    settings: Settings = request.app.state.settings
    session_token = request.cookies.get(settings.session_cookie_name, "")
    if session_token:
        resolved = database.resolve_session(hash_session_token(session_token))
        if resolved is not None:
            session, user = resolved
            database.touch_session(session.id)
            request.state.auth_session_id = session.id
            return user

    supplied = request.headers.get("X-Upload-Token", "")
    if (
        settings.legacy_token_auth_enabled
        and supplied
        and secrets.compare_digest(supplied, settings.upload_token)
    ):
        legacy_owner = database.get_user(request.app.state.bootstrap_admin.id)
        if legacy_owner is not None and legacy_owner.active:
            request.state.auth_session_id = None
            # Explicit legacy mode keeps old upload clients working against only
            # the bootstrap owner's data. It never confers administrator powers.
            return replace(legacy_owner, role="user")
    raise HTTPException(status_code=401, detail="Authentication required")


AuthenticatedUser = Annotated[UserRecord, Depends(_authorize_request)]


async def _require_admin(user: AuthenticatedUser) -> UserRecord:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    return user


Administrator = Annotated[UserRecord, Depends(_require_admin)]


def create_app(
    settings: Settings | None = None,
    *,
    processor: HighlightProcessor | None = None,
    drive_downloader: DriveDownloader | None = None,
    drive_archiver: DriveArchiver | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_directories()
    database = Database(settings.database_path)
    bootstrap_admin = _ensure_bootstrap_admin(settings, database)
    cleanup = FilesystemCleanup(settings, database)
    uploads = UploadStore(settings, database, cleanup)
    jobs = JobManager(settings, database, processor)
    drive_archives = DriveArchiveManager(settings, database, drive_archiver)
    drive_imports = DriveImportManager(
        settings,
        database,
        uploads,
        jobs.enqueue,
        drive_downloader,
        cleanup,
    )
    static_dir = Path(__file__).parent / "static"
    login_rate_limiter = LoginRateLimiter()
    phone_rate_limiter = LoginRateLimiter(attempt_limit=24)
    watch_pair_limit = LoginRateLimiter(attempt_limit=12, window_seconds=300)
    watch_sync_limit = LoginRateLimiter(attempt_limit=120, window_seconds=60)
    phones = PhoneChallenges()
    login_hash_limiter = anyio.CapacityLimiter(2)
    login_pending_slots = threading.BoundedSemaphore(4)
    selected_reel_slots = anyio.Semaphore(SELECTED_REEL_CONCURRENCY)
    invalid_login_password_hash = hash_password(secrets.token_urlsafe(32))

    async def run_password_work(function: Callable[..., Any], *args: Any) -> Any:
        if not login_pending_slots.acquire(blocking=False):
            raise HTTPException(
                status_code=503,
                detail="Credential verification is busy; try again shortly",
                headers={"Retry-After": "1"},
            )
        try:
            return await anyio.to_thread.run_sync(
                function,
                *args,
                limiter=login_hash_limiter,
            )
        finally:
            login_pending_slots.release()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        database.delete_expired_sessions()
        _discard_stale_selected_reels(settings.work_dir)
        cleanup.discard_obsolete_previous_artifacts()
        cleanup.drain()
        uploads.reconcile()
        jobs.start()
        drive_imports.start()
        drive_archives.start()
        try:
            yield
        finally:
            drive_archives.shutdown()
            drive_imports.shutdown()
            jobs.shutdown()

    app = FastAPI(
        title="Ping-Pong Auto Highlight",
        version=__version__,
        lifespan=lifespan,
        root_path=settings.root_path,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    app.state.settings = settings
    app.state.database = database
    app.state.cleanup = cleanup
    app.state.uploads = uploads
    app.state.jobs = jobs
    app.state.drive_imports = drive_imports
    app.state.drive_archives = drive_archives
    app.state.bootstrap_admin = bootstrap_admin

    @app.middleware("http")
    async def secure_responses(request: Request, call_next):
        route_path = get_route_path(request.scope)
        response = await call_next(request)
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()",
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; base-uri 'none'; connect-src 'self'; "
            "img-src 'self' data:; media-src 'self' blob:; object-src 'none'; "
            "script-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        if route_path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "private, no-store")
        elif route_path == "/" or route_path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    def owner_scope(user: UserRecord) -> str | None:
        return None if user.role == "admin" else user.id

    def archive_session(request: Request, user: UserRecord) -> str | None:
        return user.id if getattr(request.state, "auth_session_id", None) else None

    def owned_upload(upload_id: str, user: UserRecord) -> UploadRecord:
        record = database.get_upload(upload_id, user_id=owner_scope(user))
        if record is None:
            raise HTTPException(status_code=404, detail="Upload not found")
        return record

    def owned_drive_import(import_id: str, user: UserRecord) -> DriveImportRecord:
        record = database.get_drive_import(import_id, user_id=owner_scope(user))
        if record is None:
            raise HTTPException(status_code=404, detail="Drive import not found")
        return record

    def owned_job(job_id: str, user: UserRecord) -> JobRecord:
        record = database.get_job(job_id, user_id=owner_scope(user))
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return record

    def require_tus(request: Request) -> None:
        if request.headers.get("Tus-Resumable") != TUS_VERSION:
            raise UploadError(412, f"Tus-Resumable must be {TUS_VERSION}")

    @app.exception_handler(UploadError)
    async def handle_upload_error(_request: Request, exc: UploadError) -> JSONResponse:
        return JSONResponse(
            {"detail": exc.detail},
            status_code=exc.status_code,
            headers=_tus_headers(settings) | exc.headers,
        )

    @app.exception_handler(DriveImportError)
    async def handle_drive_import_error(_request: Request, exc: DriveImportError) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": app.version}

    @app.get("/api/updates/authorize", status_code=204)
    async def authorize_apk(request: Request, _user: AuthenticatedUser) -> Response:
        if not getattr(request.state, "auth_session_id", None):
            raise HTTPException(status_code=401, detail="Sign in to download the app")
        return Response(status_code=204)

    @app.get("/api/maintenance/active-work")
    async def maintenance_active_work(request: Request) -> dict[str, Any]:
        supplied = request.headers.get("X-Upload-Token", "")
        maintenance_token = settings.maintenance_token or settings.upload_token
        if not supplied or not secrets.compare_digest(supplied, maintenance_token):
            raise HTTPException(status_code=401, detail="Maintenance credential required")
        active_imports = [
            record
            for record in database.list_drive_imports()
            if record.status in {"queued", "resolving", "downloading"}
        ]
        # Read jobs/uploads after imports so a Drive import that transitions into
        # a queued job between snapshots cannot disappear from both sides.
        summary = database.get_storage_summary()
        return {
            "active": bool(
                summary.uploading_count
                or summary.queued_count
                or summary.processing_count
                or active_imports
                or selected_reel_slots.value < SELECTED_REEL_CONCURRENCY
            ),
            "jobs": {
                "queued": summary.queued_count,
                "processing": summary.processing_count,
                "completed": summary.completed_count,
            },
            "drive_imports": {"active": len(active_imports)},
            "uploads": {"incomplete": summary.uploading_count},
        }

    @app.post("/api/auth/login")
    async def login(payload: LoginRequest, request: Request) -> JSONResponse:
        try:
            username = normalize_username(payload.username)
        except ValueError:
            username = ""
        client_address = _login_client_address(
            request,
            proxy_provider=settings.trusted_proxy_provider,
        )
        retry_after = login_rate_limiter.consume(client_address)
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail="Too many login attempts; try again later",
                headers={"Retry-After": str(retry_after)},
            )
        user = database.get_user_by_username(username) if username else None
        password_hash = user.password_hash if user is not None else invalid_login_password_hash
        password_matches = await run_password_work(
            verify_password,
            payload.password,
            password_hash,
        )
        if user is None or not user.active or not password_matches:
            raise HTTPException(status_code=401, detail="Invalid username or password")

        token = generate_session_token()
        expires_at = datetime.now(UTC) + timedelta(seconds=settings.session_ttl_seconds)
        try:
            database.create_session(
                user.id,
                hash_session_token(token),
                expires_at,
                expected_password_hash=user.password_hash,
                expected_role=user.role,
            )
        except StateConflict as exc:
            raise HTTPException(status_code=401, detail="Invalid username or password") from exc
        return session_response(user, token, expires_at)

    def session_response(user: UserRecord, token: str, expires_at: datetime) -> JSONResponse:
        response = JSONResponse(_user_payload(user))
        response.set_cookie(
            settings.session_cookie_name,
            token,
            max_age=settings.session_ttl_seconds,
            expires=expires_at,
            path=settings.cookie_path,
            secure=settings.session_cookie_secure,
            httponly=True,
            samesite="strict",
        )
        return response

    def phone_limit(request: Request) -> None:
        address = _login_client_address(request, proxy_provider=settings.trusted_proxy_provider)
        retry = phone_rate_limiter.consume(address)
        if retry is not None:
            raise HTTPException(429, "Try again later", headers={"Retry-After": str(retry)})

    def account_session(request: Request) -> str:
        session_id = getattr(request.state, "auth_session_id", None)
        if not session_id:
            raise HTTPException(401, "Sign in to manage linked devices")
        return session_id

    def watch_limit(request: Request, limiter: LoginRateLimiter) -> None:
        address = _login_client_address(request, proxy_provider=settings.trusted_proxy_provider)
        retry = limiter.consume(address)
        if retry:
            raise HTTPException(429, "Try again later", headers={"Retry-After": str(retry)})

    @app.post("/api/garmin/pair")
    async def start_watch(request: Request) -> dict[str, str]:
        watch_limit(request, watch_pair_limit)
        token = "hcw_" + generate_session_token()
        try:
            code = database.start_garmin_pairing(hash_session_token(token), int(time.time()))
        except OverflowError as exc:
            raise HTTPException(429, "Try again later") from exc
        return {"code": code, "token": token}

    @app.get("/api/garmin/status")
    async def poll_watch(request: Request) -> dict[str, str]:
        watch_limit(request, watch_sync_limit)
        try:
            owner = database.garmin_owner(_watch_token_hash(request), int(time.time()))
        except StateConflict as exc:
            raise HTTPException(401, "Watch link expired") from exc
        if owner is None:
            return {"state": "pending"}
        # Only an opaque account tag, so unsent marks cannot move to another account.
        tag = hashlib.sha256(f"garmin:{owner}".encode()).hexdigest()[:32]
        return {"state": "linked", "scope": tag}

    @app.post("/api/garmin/approve", status_code=204)
    async def approve_watch(
        payload: GarminApproval, request: Request, user: AuthenticatedUser
    ) -> Response:
        session_id = account_session(request)
        if request.headers.get("X-HighlightCraft-Watch") != "approve" or user.id != payload.user_id:
            raise HTTPException(403, "Account confirmation required")
        watch_limit(request, watch_pair_limit)
        if not database.approve_garmin(user.id, session_id, payload.code, int(time.time())):
            raise HTTPException(410, "Invalid or expired watch code")
        return Response(status_code=204)

    @app.get("/api/garmin")
    async def watch_details(request: Request, user: AuthenticatedUser) -> dict[str, Any]:
        account_session(request)
        return database.garmin_status(user.id)

    @app.post("/api/garmin/revoke", status_code=204)
    async def unlink_watch(request: Request, user: AuthenticatedUser) -> Response:
        account_session(request)
        if request.headers.get("X-HighlightCraft-Watch") != user.id:
            raise HTTPException(403, "Account confirmation required")
        database.unlink_garmin(user.id)
        return Response(status_code=204)

    @app.post("/api/highlights/markers")
    async def record_marker(payload: ManualLap, request: Request) -> dict[str, int]:
        watch_limit(request, watch_sync_limit)
        token_hash = _watch_token_hash(request)
        received = int(time.time())
        if payload.occurred_at > received + 300:
            raise HTTPException(422, "Check watch time")
        if not database.record_garmin_marker(token_hash, payload.occurred_at, received):
            raise HTTPException(401, "Watch authorization required")
        return {"occurred_at": payload.occurred_at}

    @app.post("/api/auth/phone/start")
    async def start_phone(payload: PhoneStart, request: Request) -> dict[str, str | None]:
        phone_limit(request)
        sponsor = None
        if payload.mode == "upgrade":
            await _authorize_request(request)
            sponsor = account_session(request)
        try:
            return phones.start(
                parse_phone_key(payload.public_key),
                register=payload.mode != "login",
                sponsor=sponsor,
            )
        except ValueError as exc:
            raise HTTPException(400, "Invalid phone key") from exc
        except OverflowError as exc:
            raise HTTPException(429, "Try again later") from exc

    @app.post("/api/auth/phone/approve", status_code=204)
    async def approve_phone(
        payload: PhoneApproval, request: Request, user: AuthenticatedUser
    ) -> Response:
        phone_limit(request)
        session_id = account_session(request)
        if request.headers.get("X-HighlightCraft-Phone") != "approve" or user.id != payload.user_id:
            raise HTTPException(403, "Account confirmation required")
        if not phones.approve(payload.approval, session_id):
            raise HTTPException(410, "Expired phone link")
        return Response(status_code=204)

    @app.post("/api/auth/phone/finish")
    async def finish_phone(payload: PhoneProof, request: Request) -> JSONResponse:
        phone_limit(request)
        try:
            entry = phones.finish(payload.challenge, payload.signature)
        except WaitingForApproval as exc:
            raise HTTPException(409, "Pending phone approval") from exc
        if entry is None:
            raise HTTPException(401, "Invalid or expired phone proof")
        token = generate_session_token()
        expires_at = datetime.now(UTC) + timedelta(seconds=settings.session_ttl_seconds)
        try:
            user = database.phone_session(
                entry.key,
                hash_session_token(token),
                expires_at,
                register=entry.registration,
                upgrade=entry.upgrade,
                sponsor=entry.sponsor,
                approved_at=entry.approved_at,
            )
        except StateConflict as exc:
            raise HTTPException(403, "Phone authorization required") from exc
        return session_response(user, token, expires_at)

    @app.post("/api/auth/phone/revoke", status_code=204)
    async def revoke_phones(request: Request, user: AuthenticatedUser) -> Response:
        account_session(request)
        if request.headers.get("X-HighlightCraft-Phone") != "revoke":
            raise HTTPException(403, "Account confirmation required")
        database.forget_phones(user.id)
        return Response(status_code=204)

    @app.get("/api/auth/me")
    async def auth_me(user: AuthenticatedUser) -> dict[str, Any]:
        return _user_payload(user)

    @app.post("/api/auth/logout")
    async def logout(request: Request) -> Response:
        token = request.cookies.get(settings.session_cookie_name, "")
        if token:
            database.revoke_session_by_token_hash(hash_session_token(token))
        response = Response(status_code=204)
        if not settings.root_path:
            response.headers["Clear-Site-Data"] = '"cache"'
        response.delete_cookie(
            settings.session_cookie_name,
            path=settings.cookie_path,
            secure=settings.session_cookie_secure,
            httponly=True,
            samesite="strict",
        )
        return response

    @app.post("/api/auth/change-password")
    async def change_password(
        payload: ChangePasswordRequest,
        request: Request,
        user: AuthenticatedUser,
    ) -> JSONResponse:
        client_address = _login_client_address(
            request,
            proxy_provider=settings.trusted_proxy_provider,
        )
        retry_after = login_rate_limiter.consume(client_address)
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail="Too many credential attempts; try again later",
                headers={"Retry-After": str(retry_after)},
            )
        current_password_matches = await run_password_work(
            verify_password,
            payload.current_password,
            user.password_hash,
        )
        if not current_password_matches:
            raise HTTPException(status_code=401, detail="Current password is incorrect")
        password_hash = await run_password_work(
            hash_password,
            payload.new_password,
        )
        token = generate_session_token()
        expires_at = datetime.now(UTC) + timedelta(seconds=settings.session_ttl_seconds)
        changed = database.change_password_and_create_session(
            user.id,
            expected_password_hash=user.password_hash,
            new_password_hash=password_hash,
            token_hash=hash_session_token(token),
            expires_at=expires_at,
        )
        if changed is None:
            raise HTTPException(
                status_code=401,
                detail="Credentials changed while this request was in progress; sign in again",
            )
        updated, _session = changed
        response = JSONResponse(_user_payload(updated))
        response.set_cookie(
            settings.session_cookie_name,
            token,
            max_age=settings.session_ttl_seconds,
            expires=expires_at,
            path=settings.cookie_path,
            secure=settings.session_cookie_secure,
            httponly=True,
            samesite="strict",
        )
        return response

    @app.get("/api/admin/users")
    async def list_users(
        _admin: Administrator,
    ) -> dict[str, Any]:
        users = database.list_users(limit=500)
        return {
            "users": [_user_payload(record) for record in users],
            "total": database.count_users(),
        }

    @app.post("/api/admin/users", status_code=201)
    async def create_user(
        payload: CreateUserRequest,
        _admin: Administrator,
    ) -> dict[str, Any]:
        password_hash = await run_password_work(
            hash_password,
            payload.password,
        )
        try:
            record = database.create_user(
                payload.username,
                password_hash,
                display_name=payload.display_name,
                role=payload.role,
            )
        except StateConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _user_payload(record)

    @app.patch("/api/admin/users/{user_id}")
    async def update_user(
        user_id: str,
        payload: UpdateUserRequest,
        admin: Administrator,
    ) -> dict[str, Any]:
        target = database.get_user(user_id)
        if target is None:
            raise HTTPException(status_code=404, detail="User not found")
        fields = payload.model_fields_set
        if not fields:
            raise HTTPException(status_code=422, detail="No user changes were provided")
        for required_field in ("password", "role", "active"):
            if required_field in fields and getattr(payload, required_field) is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"{required_field} cannot be null",
                )
        if target.id == admin.id:
            if "active" in fields and payload.active is False:
                raise HTTPException(
                    status_code=409,
                    detail="You cannot deactivate your own account",
                )
            if "role" in fields and payload.role != "admin":
                raise HTTPException(status_code=409, detail="You cannot remove your own admin role")
        display_name: str | None = None
        if "display_name" in fields:
            display_name = (payload.display_name or target.username).strip()
        password_hash = None
        if "password" in fields and payload.password is not None:
            password_hash = await run_password_work(
                hash_password,
                payload.password,
            )
        try:
            updated = database.update_user(
                target.id,
                display_name=display_name,
                role=payload.role if "role" in fields else None,
                password_hash=password_hash,
                active=payload.active if "active" in fields else None,
            )
        except (StateConflict, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        assert updated is not None
        return _user_payload(updated)

    @app.get("/api/storage")
    async def storage_summary(
        _admin: Administrator,
    ) -> dict[str, Any]:
        summary = database.get_storage_summary()
        output_bytes, output_count = _tree_usage(settings.outputs_dir)
        used_bytes, _data_file_count = _tree_usage(settings.data_dir)
        disk = shutil.disk_usage(settings.data_dir)
        return {
            "summary": {
                "upload_count": summary.upload_count,
                "source_count": summary.upload_count,
                "source_bytes": summary.source_bytes,
                "output_count": output_count,
                "output_bytes": output_bytes,
                "used_bytes": used_bytes,
                "capacity_bytes": disk.total,
                "free_bytes": disk.free,
                "uploading_count": summary.uploading_count,
                "queued_count": summary.queued_count,
                "processing_count": summary.processing_count,
                "completed_count": summary.completed_count,
                "failed_count": summary.failed_count,
            }
        }

    @app.get("/api/config")
    async def public_config(request: Request, user: AuthenticatedUser) -> dict[str, Any]:
        return {
            "chunk_size": min(8 * 1024**2, settings.max_chunk_bytes),
            "max_upload_size": settings.max_upload_bytes,
            "video_sample_fps": settings.video_sample_fps,
            "minimum_point_score_ratio": settings.minimum_point_score_ratio,
            "max_points": settings.max_points,
            "reel_target_seconds": settings.reel_target_seconds,
            "clip_pre_roll_seconds": settings.clip_pre_roll_seconds,
            "clip_post_roll_seconds": settings.clip_post_roll_seconds,
            "drive_archive_enabled": (
                drive_archives.binding is not None and
                archive_session(request, user) == settings.drive_archive_owner_id
            ),
        }

    @app.get("/api/uploads")
    async def list_uploads(
        user: AuthenticatedUser,
        scope: Literal["mine", "all"] = "mine",
    ) -> dict[str, list[dict[str, Any]]]:
        if scope == "all" and user.role != "admin":
            raise HTTPException(status_code=403, detail="Administrator access required")
        user_id = None if scope == "all" else user.id
        return {
            "uploads": [
                _upload_payload(
                    upload,
                    owner=database.get_user(upload.user_id)
                    if scope == "all" and upload.user_id
                    else None,
                )
                for upload in database.list_uploads(
                    user_id=user_id,
                    status="uploading",
                    limit=500,
                )
            ]
        }

    @app.get("/api/drive-imports")
    async def list_drive_imports(
        user: AuthenticatedUser,
        scope: Literal["mine", "all"] = "mine",
    ) -> dict[str, list[dict[str, Any]]]:
        if scope == "all" and user.role != "admin":
            raise HTTPException(status_code=403, detail="Administrator access required")
        user_id = None if scope == "all" else user.id
        return {
            "imports": [
                _drive_import_payload(
                    record,
                    owner=database.get_user(record.user_id)
                    if scope == "all" and record.user_id
                    else None,
                )
                for record in database.list_drive_imports(user_id=user_id)
            ]
        }

    @app.post(
        "/api/drive-imports",
        status_code=202,
    )
    async def create_drive_import(
        payload: DriveImportRequest,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        return _drive_import_payload(
            drive_imports.submit(payload.url, user_id=user.id, review_first=payload.review_first)
        )

    @app.post(
        "/api/drive-imports/{import_id}/retry",
        status_code=202,
    )
    async def retry_drive_import(
        import_id: str,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        owned_drive_import(import_id, user)
        return _drive_import_payload(drive_imports.retry(import_id, user_id=owner_scope(user)))

    @app.delete(
        "/api/drive-imports/{import_id}",
        status_code=204,
    )
    async def delete_drive_import(
        import_id: str,
        user: AuthenticatedUser,
    ) -> Response:
        owned_drive_import(import_id, user)
        drive_imports.delete(import_id, user_id=owner_scope(user))
        return Response(status_code=204)

    @app.options("/api/uploads")
    async def upload_options() -> Response:
        return Response(status_code=204, headers=_tus_headers(settings))

    @app.post("/api/uploads")
    async def create_upload(
        request: Request,
        user: AuthenticatedUser,
    ) -> Response:
        require_tus(request)
        try:
            upload_length = int(request.headers["Upload-Length"])
        except (KeyError, ValueError) as exc:
            raise UploadError(400, "A valid Upload-Length header is required") from exc
        metadata = _metadata(request.headers.get("Upload-Metadata"))
        archive_binding = (
            drive_archives.binding
            if archive_session(request, user) == settings.drive_archive_owner_id
            else None
        )
        record = uploads.create(
            metadata.get("filename", "video.mp4"),
            upload_length,
            metadata.get("filetype", "application/octet-stream"),
            user_id=user.id,
            drive_archive_binding=archive_binding,
            review_first=metadata.get("workflow") == "review",
        )
        return Response(
            status_code=201,
            headers=_tus_headers(settings)
            | {
                "Location": f"{settings.root_path}/api/uploads/{record.id}",
                "Upload-Offset": "0",
                "Upload-Length": str(record.size),
            },
        )

    @app.head("/api/uploads/{upload_id}")
    async def head_upload(
        upload_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> Response:
        require_tus(request)
        owned_upload(upload_id, user)
        record = uploads.get(upload_id)
        return Response(
            status_code=200,
            headers=_tus_headers(settings)
            | {
                "Upload-Offset": str(record.offset),
                "Upload-Length": str(record.size),
                "Upload-Metadata": "",
            },
        )

    @app.get("/api/uploads/{upload_id}")
    async def get_upload(
        upload_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        owned_upload(upload_id, user)
        viewer = archive_session(request, user)
        archive = database.get_drive_archive(upload_id, user_id=viewer) if viewer else None
        return _upload_payload(uploads.get(upload_id), drive_archive=archive)

    @app.post("/api/uploads/{upload_id}/drive-archive/retry", status_code=202)
    async def retry_drive_archive(
        upload_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        viewer = archive_session(request, user)
        archive = database.get_drive_archive(upload_id, user_id=viewer) if viewer else None
        if viewer is None or archive is None:
            raise HTTPException(status_code=404, detail="Drive archive not found")
        if drive_archives.binding is None or archive.binding != drive_archives.binding:
            raise HTTPException(
                status_code=409, detail="The configured Drive destination has changed",
            )
        database.retry_drive_archive(upload_id, binding=drive_archives.binding, user_id=viewer)
        drive_archives.enqueue(upload_id)
        updated = _drive_archive_payload(
            database.get_drive_archive(upload_id, user_id=viewer),
            upload=database.get_upload(upload_id, user_id=viewer),
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Drive archive not found")
        return updated

    @app.delete("/api/uploads/{upload_id}")
    async def delete_upload(
        upload_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> Response:
        require_tus(request)
        owned_upload(upload_id, user)
        await uploads.delete(upload_id)
        return Response(status_code=204, headers=_tus_headers(settings))

    @app.patch("/api/uploads/{upload_id}")
    async def append_upload(
        upload_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> Response:
        require_tus(request)
        owned_upload(upload_id, user)
        if (
            request.headers.get("Content-Type", "").split(";", 1)[0]
            != "application/offset+octet-stream"
        ):
            raise UploadError(415, "Content-Type must be application/offset+octet-stream")
        try:
            expected_offset = int(request.headers["Upload-Offset"])
        except (KeyError, ValueError) as exc:
            raise UploadError(400, "A valid Upload-Offset header is required") from exc
        try:
            content_length = (
                int(request.headers["Content-Length"])
                if "Content-Length" in request.headers
                else None
            )
        except ValueError as exc:
            raise UploadError(400, "Content-Length is invalid") from exc

        record, job = await uploads.append(
            upload_id,
            expected_offset,
            request.stream(),
            content_length=content_length,
            checksum_header=request.headers.get("Upload-Checksum"),
            on_complete=jobs.enqueue,
        )
        response_headers = _tus_headers(settings) | {"Upload-Offset": str(record.offset)}
        if job:
            drive_archives.enqueue(record.id)
            response_headers["Upload-Job-Id"] = job.id
        return Response(status_code=204, headers=response_headers)

    def enriched_job_payload(
        record: JobRecord,
        *,
        include_owner: bool = False,
        drive_upload_ids: set[str] | None = None,
        archive_viewer: str | None = None,
    ) -> dict[str, Any]:
        upload = database.get_upload(record.upload_id)
        owner = (
            database.get_user(upload.user_id)
            if include_owner and upload is not None and upload.user_id
            else None
        )
        source_type = (
            "google_drive"
            if drive_upload_ids is not None and record.upload_id in drive_upload_ids
            else "upload"
        )
        payload = _job_payload(
            record,
            upload=upload,
            owner=owner,
            source_type=source_type,
            root_path=settings.root_path,
        )
        archive = (
            database.get_drive_archive(record.upload_id, user_id=archive_viewer)
            if archive_viewer and upload is not None and upload.user_id == archive_viewer
            else None
        )
        payload["drive_archive"] = _drive_archive_payload(archive, upload=upload)
        return payload

    @app.get("/api/jobs")
    async def list_jobs(
        request: Request,
        user: AuthenticatedUser,
        scope: Literal["mine", "all"] | None = None,
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        if scope == "all" and user.role != "admin":
            raise HTTPException(status_code=403, detail="Administrator access required")
        user_id = None if scope == "all" else user.id
        records = database.list_jobs(limit, offset=offset, user_id=user_id)
        drive_upload_ids = {
            record.upload_id
            for record in database.list_drive_imports(include_completed=True)
            if record.upload_id is not None
        }
        payload: dict[str, Any] = {
            "jobs": [
                enriched_job_payload(
                    record,
                    include_owner=scope == "all" and user.role == "admin",
                    drive_upload_ids=drive_upload_ids,
                    archive_viewer=archive_session(request, user),
                )
                for record in records
            ]
        }
        if scope is not None or "limit" in request.query_params or "offset" in request.query_params:
            payload |= {
                "total": database.count_jobs(user_id=user_id),
                "limit": limit,
                "offset": offset,
            }
        return payload

    @app.get("/api/jobs/{job_id}")
    async def get_job(
        job_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        job = owned_job(job_id, user)
        drive_upload_ids = {
            record.upload_id
            for record in database.list_drive_imports(include_completed=True)
            if record.upload_id is not None
        }
        return enriched_job_payload(
            job,
            include_owner=user.role == "admin",
            drive_upload_ids=drive_upload_ids,
            archive_viewer=archive_session(request, user),
        )

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    async def retry_job(
        job_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        owned_job(job_id, user)
        try:
            if not jobs.retry(job_id, user_id=owner_scope(user)):
                raise HTTPException(status_code=404, detail="Job not found")
        except StateConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        updated = database.get_job(job_id)
        assert updated is not None
        return enriched_job_payload(
            updated,
            include_owner=user.role == "admin",
            archive_viewer=archive_session(request, user),
        )

    @app.post("/api/jobs/{job_id}/reprocess", status_code=202)
    async def reprocess_job(
        job_id: str,
        request: Request,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        owned_job(job_id, user)
        try:
            if not jobs.reprocess(job_id, user_id=owner_scope(user)):
                raise HTTPException(status_code=404, detail="Job not found")
        except StateConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        updated = database.get_job(job_id)
        assert updated is not None
        return enriched_job_payload(
            updated,
            include_owner=user.role == "admin",
            archive_viewer=archive_session(request, user),
        )

    @app.delete("/api/jobs/{job_id}", status_code=204)
    async def delete_job(
        job_id: str,
        user: AuthenticatedUser,
    ) -> Response:
        job = owned_job(job_id, user)
        upload = database.get_upload(job.upload_id)
        if upload is None:
            raise HTTPException(status_code=404, detail="Source video not found")
        if not _is_within(upload.path, settings.uploads_dir):
            raise HTTPException(status_code=500, detail="Stored source path is invalid")
        try:
            cleanup_targets = [
                (upload.path, "file"),
                (UploadStore.part_path(upload), "file"),
                *(
                    (temporary, "file")
                    for temporary in settings.uploads_dir.glob(f".{upload.id}.*.chunk")
                ),
                (settings.outputs_dir / job.id, "tree"),
                (settings.work_dir / job.id, "tree"),
                (settings.work_dir / f".{job.id}.previous", "tree"),
            ]
            deleted = database.delete_job(
                job.id,
                user_id=owner_scope(user),
                cleanup_targets=cleanup_targets,
            )
        except StateConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if deleted is None:
            raise HTTPException(status_code=404, detail="Job not found")
        cleanup.drain()
        return Response(status_code=204)

    def job_and_upload(
        job_id: str,
        user: UserRecord,
    ) -> tuple[JobRecord, UploadRecord]:
        job = owned_job(job_id, user)
        upload = database.get_upload(job.upload_id)
        if upload is None:
            raise HTTPException(status_code=404, detail="Source video not found")
        return job, upload

    @app.get("/api/jobs/{job_id}/source")
    async def stream_source(
        job_id: str,
        request: Request,
        user: AuthenticatedUser,
        download: bool = False,
    ) -> MediaFileResponse:
        _job, upload = job_and_upload(job_id, user)
        source = upload.path.resolve()
        if not _is_within(source, settings.uploads_dir) or not source.is_file():
            raise HTTPException(status_code=404, detail="Source video not found")
        guessed_type = mimetypes.guess_type(upload.filename)[0]
        media_type = (
            upload.content_type
            if upload.content_type.startswith("video/")
            else guessed_type or "application/octet-stream"
        )
        return MediaFileResponse(
            source,
            request,
            media_type=media_type,
            filename=upload.filename if download else None,
        )

    @app.get("/api/jobs/{job_id}/annotations")
    async def list_annotations(
        job_id: str,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        job, _upload = job_and_upload(job_id, user)
        return {
            "job_id": job.id,
            "upload_id": job.upload_id,
            "annotations": [
                _annotation_payload(record) for record in database.list_annotations(job.upload_id)
            ],
        }

    @app.post(
        "/api/jobs/{job_id}/annotations",
        status_code=201,
    )
    async def create_annotation(
        job_id: str,
        payload: AnnotationRequest,
        user: AuthenticatedUser,
    ) -> dict[str, Any]:
        job, _upload = job_and_upload(job_id, user)
        if not math.isfinite(payload.start) or not math.isfinite(payload.end):
            raise HTTPException(status_code=422, detail="Annotation times must be finite")
        if payload.end <= payload.start:
            raise HTTPException(status_code=422, detail="Annotation end must follow start")
        duration = (job.result or {}).get("media", {}).get("duration")
        if not isinstance(duration, (int, float)) or not math.isfinite(duration):
            raise HTTPException(status_code=409, detail="Source duration is not available yet")
        if payload.start >= duration or payload.end > duration:
            raise HTTPException(status_code=422, detail="Annotation exceeds source duration")
        record = database.create_annotation(
            job.upload_id,
            label=payload.label,
            start=round(payload.start, 3),
            end=round(payload.end, 3),
            note=payload.note.strip(),
        )
        return _annotation_payload(record)

    @app.delete(
        "/api/jobs/{job_id}/annotations/{annotation_id}",
        status_code=204,
    )
    async def delete_annotation(
        job_id: str,
        annotation_id: str,
        user: AuthenticatedUser,
    ) -> Response:
        job, _upload = job_and_upload(job_id, user)
        if not database.delete_annotation(job.upload_id, annotation_id):
            raise HTTPException(status_code=404, detail="Annotation not found")
        return Response(status_code=204)

    @app.post("/api/jobs/{job_id}/selected-reel", response_class=SelectedReelResponse)
    async def selected_reel(job_id: str, request: Request, user: AuthenticatedUser) -> Response:
        job = owned_job(job_id, user)
        if job.status != "completed" or not job.result:
            raise HTTPException(status_code=409, detail="The job has no completed result")
        try:
            selection = await _selected_reel_request(request)
        except ClientDisconnect:
            return Response(status_code=499)
        paths = _selected_clip_paths(job, settings.outputs_dir, selection.filenames)
        try:
            selected_reel_slots.acquire_nowait()
        except anyio.WouldBlock as exc:
            raise HTTPException(
                status_code=503,
                detail="Selected reels are busy; try again shortly",
                headers={"Retry-After": "5"},
            ) from exc

        directory = None
        response = None

        def release() -> None:
            try:
                if directory is not None:
                    directory.cleanup()
            finally:
                selected_reel_slots.release()

        try:
            if selected_reel_slots.value == SELECTED_REEL_CONCURRENCY - 1:
                _discard_stale_selected_reels(settings.work_dir)
            directory = tempfile.TemporaryDirectory(
                dir=settings.work_dir, prefix=SELECTED_REEL_TEMP_PREFIX
            )
            destination = Path(directory.name) / "selected_points_reel.mp4"
            failure = None
            with anyio.CancelScope() as disconnected:
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(_watch_reel_disconnect, request, disconnected)
                    try:
                        with anyio.fail_after(SELECTED_REEL_BUILD_SECONDS):
                            await build_selected_reel(paths, destination)
                    except (MediaError, OSError, TimeoutError) as exc:
                        failure = exc
                    finally:
                        tasks.cancel_scope.cancel()
            if disconnected.cancel_called:
                return Response(status_code=499)

            # A retry/reprocess can replace the job's directory while FFmpeg reads it.
            current_job = owned_job(job_id, user)
            if current_job.status != "completed" or current_job.updated_at != job.updated_at:
                raise HTTPException(status_code=409, detail="The job changed during reel creation")
            if isinstance(failure, TimeoutError):
                raise HTTPException(status_code=504, detail="Creating the selected reel timed out")
            if isinstance(failure, SelectedReelTooLarge):
                raise HTTPException(status_code=413, detail=str(failure))
            if failure is not None:
                raise HTTPException(status_code=500, detail="Could not create the selected reel")
            response = SelectedReelResponse(destination, release)
            return response
        finally:
            if response is None:
                release()

    @app.get("/api/jobs/{job_id}/files/{filename}")
    async def download_file(
        job_id: str,
        filename: str,
        request: Request,
        user: AuthenticatedUser,
        download: bool = False,
    ) -> Response:
        job = owned_job(job_id, user)
        if not job.result:
            raise HTTPException(status_code=404, detail="Result not found")
        items = job.result.get("files", [])
        item = next((item for item in items if item["name"] == filename), None)
        if item is None:
            raise HTTPException(status_code=404, detail="Result file not found")
        job_dir = (settings.outputs_dir / job_id).resolve()
        path = (job_dir / filename).resolve()
        if path.parent != job_dir or not path.is_file():
            raise HTTPException(status_code=404, detail="Result file not found")
        media_type = "application/json" if path.suffix == ".json" else "video/mp4"
        if media_type != "video/mp4":
            return FileResponse(
                path,
                media_type=media_type,
                filename=filename if download else None,
            )
        download_name = None
        if download:
            upload = database.get_upload(job.upload_id)
            original = upload.filename if upload is not None else None
            display = source_display_metadata(original, job.result)
            download_name = _result_download_name(item, display)
        return MediaFileResponse(
            path,
            request,
            media_type=media_type,
            filename=download_name,
        )

    @app.get("/")
    async def index() -> Response:
        return html_page(static_dir / "index.html", settings.root_path)

    from pingpong_highlight import cut_api, experiment_review, job_review

    cut_api.install(app, settings, job_and_upload, selected_reel_slots)
    job_review.install(app, settings, job_and_upload)
    experiment_review.install(app, settings, static_dir)
    app.mount(
        "/static",
        AppStaticFiles(directory=static_dir, root_path=settings.root_path),
        name="static",
    )
    return app
