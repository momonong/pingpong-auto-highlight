from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
import httpx2
import numpy as np
import pytest

from pingpong_highlight.auth import hash_session_token
from pingpong_highlight.config import Settings
from pingpong_highlight.pipeline import media
from pingpong_highlight.pipeline.media import MediaError
from pingpong_highlight.web import create_app

FIRST = "point_001_rank_03.mp4"
SECOND = "clip_02.mp4"
THIRD = "highlight_003_rank_01.mp4"
WHOLE_REEL = "best_points_reel.mp4"


@pytest.fixture
def match(tmp_path: Path):
    settings = Settings(data_dir=tmp_path, upload_token="test-secret")
    app = create_app(settings)
    database = app.state.database
    owner = database.create_user("owner", "login unused")
    viewer = database.create_user("viewer", "login unused")
    expires = datetime.now(UTC) + timedelta(hours=1)
    for user in (owner, viewer):
        database.create_session(user.id, hash_session_token(user.username), expires)

    source = settings.uploads_dir / "test-source.mp4"
    source.touch()
    _, job = database.register_completed_upload(
        "test-upload", source.name, 0, "video/mp4", source, user_id=owner.id
    )
    job_dir = settings.outputs_dir / job.id
    job_dir.mkdir()
    result = {
        "files": [
            {"name": WHOLE_REEL, "kind": "reel"},
            {"name": THIRD, "kind": "clip"},
            {"name": SECOND},
            {"name": FIRST, "kind": "point"},
            {"name": "point_004_rank_02.mp4", "kind": "other"},
            {"name": "special.mp4", "kind": "point"},
        ],
    }
    assert database.claim_job(job.id)
    database.finish_job(job.id, result)
    return app, f"/api/jobs/{job.id}/selected-reel", job_dir


def _ffmpeg(*args: str) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *args],
        check=True,
        capture_output=True,
        timeout=10,
    ).stdout


def _clip(
    path: Path,
    color: str,
    tone: int | None,
    *,
    size: str = "96x64",
    fps: int = 10,
    duration: float = 0.8,
    audio_duration: float | None = None,
    audio_offset: float = 0.0,
) -> None:
    inputs = ["-f", "lavfi", "-i", f"color=c={color}:s={size}:r={fps}:d={duration}"]
    if tone is not None:
        inputs += [
            "-itsoffset",
            str(audio_offset),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={tone}:sample_rate=48000:d={audio_duration or duration}",
        ]
    _ffmpeg(
        *inputs,
        "-c:v",
        "libx264",
        "-threads:v",
        "1",
        "-c:a",
        "aac",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart+negative_cts_offsets",
        str(path),
    )


def _video(path: Path) -> np.ndarray:
    samples = _ffmpeg(
        "-i",
        str(path),
        "-an",
        "-vf",
        "scale=1:1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-threads:v",
        "1",
        "-",
    )
    return np.frombuffer(samples, dtype=np.uint8).reshape(-1, 3)


def _audio(path: Path, *, native_channels: bool = False) -> np.ndarray:
    channels = [] if native_channels else ["-ac", "1"]
    samples = _ffmpeg("-i", str(path), "-vn", *channels, "-ar", "48000", "-f", "s16le", "-")
    return np.frombuffer(samples, dtype="<i2")


def _frequency(audio: np.ndarray, start: float, end: float) -> float:
    samples = audio[int(start * 48000) : int(end * 48000)]
    return np.argmax(np.abs(np.fft.rfft(samples))) * 48000 / samples.size


def _duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        timeout=10,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def _post(match, names, *, user="owner"):
    app, url, _ = match

    async def request():
        cookies = {} if user is None else {app.state.settings.session_cookie_name: user}
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="http://test",
            cookies=cookies,
        ) as client:
            return await client.post(url, json={"filenames": names})

    return anyio.run(request)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg")
def test_selected_reel_has_only_requested_frames_and_audio_in_match_order(match, tmp_path):
    app, _, job_dir = match
    _clip(job_dir / FIRST, "red", 440)
    _clip(job_dir / SECOND, "green", 550)
    _clip(job_dir / THIRD, "blue", 660)

    response = _post(match, [THIRD, FIRST])

    assert response.status_code == 200, response.text if response.status_code != 200 else ""
    assert response.headers["content-type"] == "video/mp4"
    assert int(response.headers["content-length"]) == len(response.content)
    assert response.headers["cache-control"] == "private, no-store"
    destination = tmp_path / "received.mp4"
    destination.write_bytes(response.content)
    video = _video(destination)
    assert len(video) == 16
    assert [*video.argmax(axis=1)] == [0] * 8 + [2] * 8
    assert _duration(destination) == pytest.approx(1.6, abs=0.06)
    # The source audio is mono, the fallback renders stereo.
    # Raw decoding can include the AAC encoder priming at each clip boundary.
    audio = _audio(destination, native_channels=True)
    assert len(audio) / 48000 == pytest.approx(1.6, abs=0.08)
    assert _frequency(audio, 0.15, 0.65) == pytest.approx(440, abs=4)
    assert _frequency(audio, 0.95, 1.45) == pytest.approx(660, abs=4)
    assert not list(app.state.settings.work_dir.iterdir())


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg")
def test_selected_reel_normalizes_mixed_clips_and_keeps_available_audio(match, tmp_path):
    _, _, job_dir = match
    _clip(job_dir / FIRST, "red", 440)
    _clip(job_dir / SECOND, "green", None, size="80x80")

    response = _post(match, [SECOND, FIRST])

    assert response.status_code == 200, response.text if response.status_code != 200 else ""
    destination = tmp_path / "received.mp4"
    destination.write_bytes(response.content)
    video = _video(destination)
    assert [*video.argmax(axis=1)] == [0] * 8 + [1] * 8
    audio = _audio(destination)
    assert len(audio) / 48000 == pytest.approx(1.6, abs=0.06)
    assert _frequency(audio, 0.15, 0.65) == pytest.approx(440, abs=4)
    assert np.max(np.abs(audio[48000:70000])) <= 4


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg")
def test_selected_reel_trims_audio_past_the_end_of_the_video(match, tmp_path):
    _, _, job_dir = match
    _clip(job_dir / FIRST, "red", 440, fps=30, duration=1.0)
    _clip(job_dir / THIRD, "blue", 660, fps=30, duration=1.0, audio_duration=2.0)

    response = _post(match, [THIRD, FIRST])

    assert response.status_code == 200
    destination = tmp_path / "received.mp4"
    destination.write_bytes(response.content)
    assert _duration(destination) == pytest.approx(2.0, abs=0.06)
    assert [*_video(destination).argmax(axis=1)] == [0] * 30 + [2] * 30
    audio = _audio(destination)
    assert len(audio) / 48000 == pytest.approx(2.0, abs=0.06)
    assert _frequency(audio, 0.1, 0.7) == pytest.approx(440, abs=4)
    assert _frequency(audio, 1.2, 1.8) == pytest.approx(660, abs=4)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg")
def test_selected_reel_preserves_delayed_audio_when_transcoding(match, tmp_path):
    _, _, job_dir = match
    _clip(
        job_dir / FIRST,
        "red",
        440,
        fps=30,
        duration=1.0,
        audio_duration=0.35,
        audio_offset=0.5,
    )
    _clip(job_dir / THIRD, "blue", 660, size="80x80", fps=30, duration=1.0)

    response = _post(match, [THIRD, FIRST])

    assert response.status_code == 200
    destination = tmp_path / "received.mp4"
    destination.write_bytes(response.content)
    assert _duration(destination) == pytest.approx(2.0, abs=0.06)
    audio = _audio(destination)
    assert np.max(np.abs(audio[4800:14400])) <= 4
    assert _frequency(audio, 0.55, 0.75) == pytest.approx(440, abs=6)
    assert np.max(np.abs(audio[43200:46560])) <= 4
    assert _frequency(audio, 1.2, 1.8) == pytest.approx(660, abs=4)


def test_selected_reel_requires_authentication_and_job_access(match):
    assert _post(match, [FIRST, SECOND], user=None).status_code == 401
    assert _post(match, [FIRST, SECOND], user="viewer").status_code == 404


@pytest.mark.parametrize(
    ("names", "status"),
    [
        ([], 422),
        ([FIRST, FIRST], 422),
        ([FIRST, 42], 422),
        ([FIRST] * 101, 422),
        ([FIRST, "../output/clip_02.mp4"], 404),
        ([FIRST, WHOLE_REEL], 404),
        ([FIRST, "point_004_rank_02.mp4"], 404),
        ([FIRST, "special.mp4"], 404),
        ([FIRST, "clip_99.mp4"], 404),
    ],
)
def test_selected_reel_rejects_invalid_selections(match, names, status):
    _, _, job_dir = match
    (job_dir / FIRST).write_bytes(b"first")
    assert _post(match, names).status_code == status


def test_selected_reel_rejects_symlink_outside_job(match, tmp_path):
    _, _, job_dir = match
    external = tmp_path / "other-job.mp4"
    external.write_bytes(b"external")
    (job_dir / FIRST).write_bytes(b"first")
    try:
        (job_dir / SECOND).symlink_to(external)
    except OSError:
        pytest.skip("symbolic links unavailable")
    assert _post(match, [FIRST, SECOND]).status_code == 404


def test_selected_reel_requires_completed_job(match):
    app, url, _ = match
    job_id = url.split("/")[3]
    app.state.database.reprocess_job(job_id)
    assert _post(match, [FIRST, SECOND]).status_code == 409


def test_selected_reel_caps_total_selected_input_size(match, monkeypatch):
    _, _, job_dir = match
    (job_dir / FIRST).write_bytes(b"a" * 20)
    (job_dir / SECOND).write_bytes(b"b" * 20)
    monkeypatch.setattr("pingpong_highlight.web.MAX_SELECTED_REEL_BYTES", 32)
    assert _post(match, [FIRST, SECOND]).status_code == 413


@pytest.mark.parametrize("sweep_at", ["startup", "generation"])
def test_selected_reel_sweeps_only_stale_export_directories(match, tmp_path, sweep_at):
    app, _, job_dir = match
    work_dir = app.state.settings.work_dir
    old_export = work_dir / ".selected-reel-ab12cd34"
    recent_export = work_dir / ".selected-reel-ef12gh34"
    unrelated = work_dir / job_dir.name
    symlink = work_dir / ".selected-reel-ij12kl34"
    symlink_target = tmp_path / "other-artifacts"
    for directory in (old_export, recent_export, unrelated, symlink_target):
        directory.mkdir()
        (directory / "data.mp4").write_bytes(b"test")
    yesterday = time.time() - 24 * 60 * 60
    for directory in (old_export, unrelated, symlink_target):
        os.utime(directory, (yesterday, yesterday))
    created_symlink = False
    try:
        symlink.symlink_to(symlink_target, target_is_directory=True)
    except OSError:
        pass
    else:
        created_symlink = True
        if os.utime in os.supports_follow_symlinks:
            os.utime(symlink, (yesterday, yesterday), follow_symlinks=False)

    if sweep_at == "startup":

        async def start_app():
            async with app.router.lifespan_context(app):
                assert not old_export.exists()

        anyio.run(start_app)
    else:
        (job_dir / FIRST).write_bytes(b"invalid-media")
        assert _post(match, [FIRST]).status_code == 500
        assert not old_export.exists()

    assert (recent_export / "data.mp4").is_file()
    assert (unrelated / "data.mp4").is_file()
    assert (symlink_target / "data.mp4").is_file()
    if created_symlink:
        assert symlink.is_symlink()


@pytest.mark.skipif(
    os.name == "nt" or not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="POSIX process reaping and FFmpeg required",
)
def test_selected_reel_timeout_reaps_process_and_discards_temporary_files(
    match,
    tmp_path,
    monkeypatch,
):
    app, _, job_dir = match
    (job_dir / FIRST).write_bytes(b"first")
    (job_dir / SECOND).write_bytes(b"second")
    started = tmp_path / "child-pid"
    run_original = media._run_selected_reel_command

    async def run_slow_command(_command):
        await run_original(
            [
                sys.executable,
                "-c",
                "import os, pathlib, sys, time; "
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(20)",
                str(started),
            ]
        )

    monkeypatch.setattr(media, "_run_selected_reel_command", run_slow_command)
    monkeypatch.setattr("pingpong_highlight.web.SELECTED_REEL_BUILD_SECONDS", 1)
    response = _post(match, [FIRST, SECOND])

    assert response.status_code == 504
    child_pid = int(started.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    assert not list(app.state.settings.work_dir.iterdir())


def test_selected_reel_refuses_extra_concurrent_requests_and_releases_slots(match, monkeypatch):
    app, url, job_dir = match
    (job_dir / FIRST).write_bytes(b"first")
    (job_dir / SECOND).write_bytes(b"second")

    async def concurrent_requests():
        started, builds = anyio.create_memory_object_stream(2)
        release = anyio.Event()

        async def blocked_build(_paths, _destination):
            await started.send(None)
            await release.wait()
            raise MediaError("could not join test files")

        monkeypatch.setattr("pingpong_highlight.web.build_selected_reel", blocked_build)
        cookies = {app.state.settings.session_cookie_name: "owner"}
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="http://test",
            cookies=cookies,
        ) as client:

            async def post():
                return await client.post(url, json={"filenames": [FIRST, SECOND]})

            async def post_and_fail():
                assert (await post()).status_code == 500

            async def active_work():
                response = await client.get(
                    "/api/maintenance/active-work", headers={"X-Upload-Token": "test-secret"}
                )
                assert response.status_code == 200
                return response.json()["active"]

            with anyio.fail_after(10):
                assert not await active_work()
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(post_and_fail)
                    tasks.start_soon(post_and_fail)
                    await builds.receive()
                    await builds.receive()
                    assert await active_work()
                    busy = await post()
                    assert busy.status_code == 503
                    assert busy.headers["retry-after"] == "5"
                    release.set()
                assert (await post()).status_code == 500
                assert not await active_work()

    anyio.run(concurrent_requests)
    assert not list(app.state.settings.work_dir.iterdir())


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg")
def test_selected_reel_removes_temporary_files_after_disconnect(match, monkeypatch):
    app, url, job_dir = match
    _clip(job_dir / FIRST, "red", 440)
    _clip(job_dir / SECOND, "green", 550)
    monkeypatch.setattr("pingpong_highlight.web.MEDIA_CHUNK_SIZE", 256)
    body = json.dumps({"filenames": [FIRST, SECOND]}).encode()
    cookie_name = app.state.settings.session_cookie_name
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": url,
        "raw_path": url.encode(),
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"cookie", f"{cookie_name}=owner".encode()),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8000),
    }

    async def disconnect_during_download():
        started = anyio.Event()
        disconnected = anyio.Event()
        body_pending = True
        sent = []

        async def receive():
            nonlocal body_pending
            if body_pending:
                body_pending = False
                return {"type": "http.request", "body": body, "more_body": False}
            await started.wait()
            disconnected.set()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                assert list(app.state.settings.work_dir.iterdir())
                started.set()
                await disconnected.wait()

        with anyio.fail_after(10):
            await app(scope, receive, send)
        assert sent[0]["status"] == 200
        total = int(dict(sent[0]["headers"])[b"content-length"])
        assert 0 < sum(len(message.get("body", b"")) for message in sent) < total

    anyio.run(disconnect_during_download)
    assert not list(app.state.settings.work_dir.iterdir())
    assert _post(match, [FIRST, SECOND]).status_code == 200
