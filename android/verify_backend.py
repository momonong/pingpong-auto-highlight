"""對指定版本的 FastAPI 工作區執行 Android 上傳整合測試。"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import uvicorn

HOST = "127.0.0.1"
ROOT_PATH = "/highlightcraft"
CHUNK_BYTES = 8 * 1024**2
MEDIA_NAME = "桌球 合成測試.mp4"
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding"}


class SyntheticProcessor:
    def __init__(self, media: Path):
        self.expected = media.read_bytes()

    def run(
        self, source: Path, output_dir: Path, progress=None, *, source_name=None, review_first=False
    ):
        if source_name != MEDIA_NAME or source.read_bytes() != self.expected:
            raise AssertionError("上傳後的檔名或內容與合成影片不符")
        output_dir.mkdir()
        if progress is not None:
            progress(0.5, "fixture")
        reel = "best_points_reel.mp4"
        (output_dir / reel).write_bytes(self.expected)
        files = [{"name": reel, "kind": "reel"}]
        points = [{"start": 0.0, "end": 0.27}, {"start": 0.33, "end": 0.60},
                  {"start": 0.67, "end": 0.94}]
        for number, point in enumerate(points, start=1):
            name = f"point_{number:03d}_rank_{4-number:02d}.mp4"
            subprocess.run([
                "ffmpeg", "-loglevel", "error", "-nostdin", "-ss", str(point["start"]),
                "-i", str(source), "-t", "0.27", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-threads", "1",
                str(output_dir / name),
            ], check=True)
            files.append({"name": name, "kind": "point"})
        if not review_first:
            raise AssertionError("新版 Android 必須在上傳時要求先挑球")
        # Include a legacy reel so the original download and sharing checks still run.
        return {
            "source_name": source_name, "files": files, "points": points,
            "media": {"duration": 1.0},
            "candidates": [
                {"rally_start": 0.33, "rally_end": 0.60, "selection": "below-score-threshold"}
            ],
        }


class Disconnects:
    def __init__(self):
        self.events: list[str] = []
        self.accepted: list[int] = []
        self.lock = threading.Lock()

    def drop(self, request: BaseHTTPRequestHandler, response: http.client.HTTPResponse) -> bool:
        if not request.path.startswith(ROOT_PATH + "/api/uploads/"):
            return False
        with self.lock:
            if request.command == "PATCH" and response.status == 204:
                self.accepted.append(int(request.headers["Content-Length"]))
                if not self.events:
                    self.events.append("first PATCH")
                    return True
                if self.events == ["first PATCH", "recovery HEAD"] and response.getheader(
                    "Upload-Job-Id"
                ):
                    self.events.append("final PATCH")
                    return True
            if (
                request.command == "HEAD"
                and response.status == 200
                and self.events == ["first PATCH"]
            ):
                self.events.append("recovery HEAD")
                return True
        return False


def fault_proxy(backend_port: int, disconnects: Disconnects) -> ThreadingHTTPServer:
    class Proxy(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format, *_args):
            pass

        def forward(self):
            count = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(count) if count else None
            headers = {
                name: value
                for name, value in self.headers.items()
                if name.lower() not in HOP_HEADERS
            }
            with closing(http.client.HTTPConnection(HOST, backend_port, timeout=10)) as upstream:
                upstream.request(self.command, self.path, body=body, headers=headers)
                with upstream.getresponse() as response:
                    data = response.read()
                    self.close_connection = True
                    if disconnects.drop(self, response):
                        with suppress(OSError):
                            self.connection.shutdown(socket.SHUT_RDWR)
                        return
                    self.send_response_only(response.status)
                    for name, value in response.getheaders():
                        if name.lower() not in HOP_HEADERS:
                            self.send_header(name, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(data)

        do_GET = do_HEAD = do_POST = do_PATCH = forward

    return ThreadingHTTPServer((HOST, 0), Proxy)


def await_ready(server: threading.Thread, port: int) -> None:
    deadline = time.monotonic() + 15
    while server.is_alive() and time.monotonic() < deadline:
        try:
            with closing(http.client.HTTPConnection(HOST, port, timeout=0.5)) as connection:
                connection.request("GET", ROOT_PATH + "/api/health")
                with connection.getresponse() as response:
                    if response.status == 200 and json.loads(response.read()).get("status") == "ok":
                        return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.05)
    raise RuntimeError("本機 FastAPI 測試服務未就緒")


def verify(backend_root: Path, command: list[str], fixture_dir: Path) -> int:
    backend_src = (backend_root / "src").resolve()
    if not (backend_src / "pingpong_highlight" / "web.py").is_file():
        raise ValueError("--backend-root 須指向含 src/pingpong_highlight/web.py 的目錄")
    sys.path.insert(0, str(backend_src))
    from pingpong_highlight.auth import hash_password
    from pingpong_highlight.config import Settings
    from pingpong_highlight.web import create_app

    media = fixture_dir / MEDIA_NAME
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=15",
            "-t",
            "1",
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "4",
            "-threads",
            "1",
            str(media),
        ],
        check=True,
    )
    # A valid MP4 free box spans two full workspace chunks without encoding a long clip.
    padding = 2 * CHUNK_BYTES
    with media.open("ab") as output:
        output.write(padding.to_bytes(4, "big") + b"free")
        output.truncate(output.tell() + padding - 8)
    settings = Settings(
        data_dir=fixture_dir / "data",
        upload_token=secrets.token_urlsafe(32),
        bootstrap_admin_password=secrets.token_urlsafe(32),
        root_path=ROOT_PATH,
        allowed_hosts=(HOST,),
        max_chunk_bytes=CHUNK_BYTES,
        max_upload_bytes=3 * CHUNK_BYTES,
        download_min_free_bytes=0,
    )
    app = create_app(settings, processor=SyntheticProcessor(media))
    database = app.state.database
    auth_file = fixture_dir / "accounts.json"
    fixture = {"media": MEDIA_NAME}
    for account in ("owner", "other"):
        password = secrets.token_urlsafe(32)
        database.create_user("fixture-" + account, hash_password(password))
        fixture[account] = password
    auth_fd = os.open(auth_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(auth_fd, "w", encoding="utf-8") as auth:
        json.dump(fixture, auth, ensure_ascii=False)

    disconnects = Disconnects()
    with socket.create_server((HOST, 0)) as address:
        backend_port = address.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning", access_log=False, proxy_headers=False)
        )
        backend_thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [address]},
            daemon=True,
        )
        backend_thread.start()
        try:
            await_ready(backend_thread, backend_port)
            with fault_proxy(backend_port, disconnects) as proxy:
                proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
                proxy_thread.start()
                base = f"http://{HOST}:{proxy.server_port}{ROOT_PATH}"
                print("本機 FastAPI 測試服務已就緒 " + base, flush=True)
                try:
                    result = subprocess.run(
                        command,
                        env=os.environ
                        | {
                            "HIGHLIGHTCRAFT_TEST_SERVER": base,
                            "HIGHLIGHTCRAFT_TEST_ACCOUNTS": str(auth_file),
                        },
                        check=False,
                    )
                finally:
                    proxy.shutdown()
                    proxy_thread.join(timeout=5)
        finally:
            server.should_exit = True
            backend_thread.join(timeout=5)
    if result.returncode:
        return result.returncode
    if disconnects.events != ["first PATCH", "recovery HEAD", "final PATCH"]:
        raise RuntimeError("測試未涵蓋前段 PATCH、恢復 HEAD 與最後 PATCH 的斷線")
    if database.count_uploads() != 1 or database.count_jobs() != 1:
        raise RuntimeError("同一檔案未恰好建立一筆上傳與一筆工作")
    print(f"工作區確認收到的分段大小（bytes）為 {disconnects.accepted}")
    if disconnects.accepted != [CHUNK_BYTES, CHUNK_BYTES, media.stat().st_size - padding]:
        raise RuntimeError("手機沒有依工作區的分段大小上傳，或重送了已確認的資料")
    def frame_count(path: Path) -> int:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path),
        ], check=True, text=True, capture_output=True)
        return int(result.stdout.strip())

    exported = frame_count(fixture_dir / "verified-selected.mp4")
    chosen = sum(frame_count(fixture_dir / name) for name in (
        "point_001_rank_03.mp4", "point_003_rank_01.mp4",
    ))
    if exported != chosen or exported == 0:
        raise RuntimeError("Android 分享附件的影格數與勾選的第 1、3 球不符")
    print(f"Android 分享一支 MP4，FFprobe 解出 {exported} 格，與兩段所選好球的總影格數相符。")
    print("FastAPI 確認三次預定斷線、恰好一筆上傳與一筆工作。")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend-root",
        type=Path,
        required=True,
        help="已核對版本的 FastAPI 原始碼目錄",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- 後接 Android 測試命令")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("請提供 Android 測試命令")
    with tempfile.TemporaryDirectory(prefix="highlightcraft-backend-journey-") as directory:
        status = verify(args.backend_root, command, Path(directory))
    raise SystemExit(status)


if __name__ == "__main__":
    main()
