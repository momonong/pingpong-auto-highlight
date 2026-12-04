"""Exercise the checked-in HP Caddy APK route with a temporary real Studio login."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import requests
import uvicorn

from pingpong_highlight.config import Settings
from pingpong_highlight.web import create_app


def listening_socket():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    return sock


def exercise(source, root, *, version_code, manifest_dir=None):
    media = root / "mobile"
    media.mkdir()
    target = media / f"highlightcraft-{version_code}.apk"
    shutil.copyfile(source, target)
    filenames = ("latest.json", "latest-v2.json")
    expected_feeds = {}
    for filename in filenames:
        payload = (manifest_dir / filename).read_bytes() if manifest_dir else b"{}\n"
        (media / filename).write_bytes(payload)
        expected_feeds[filename] = payload
    snippet = Path(__file__).resolve().parents[1] / "deploy/hp/pingpong.caddy"
    with listening_socket() as api_socket, listening_socket() as gateway_socket:
        api_port = api_socket.getsockname()[1]
        gateway_port = gateway_socket.getsockname()[1]
        caddy_config = root / "Caddyfile"
        tls_fixture = "{\n  auto_https off\n  admin off\n}\n"
        content = snippet.read_text().replace("/srv/highlightcraft-mobile", str(media))
        content = content.replace("127.0.0.1:18127", f"127.0.0.1:{api_port}")
        caddy_config.write_text(tls_fixture + f"http://:{gateway_port} {{\n  bind 127.0.0.1\n" + content + "}\n")
        gateway_socket.close()
        settings = Settings(data_dir=root / "app", upload_token="test-upload-token",
                            bootstrap_admin_password="test-password-123",
                            root_path="/pingpong", legacy_token_auth_enabled=True)
        app = create_app(settings)
        backend = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=backend.run, kwargs={"sockets": [api_socket]}, daemon=True)
        thread.start()
        env = {**os.environ, "XDG_DATA_HOME": str(root / "xdg-data"),
               "XDG_CONFIG_HOME": str(root / "xdg-config")}
        subprocess.run(["caddy", "validate", "--config", str(caddy_config)], env=env,
                       check=True, capture_output=True)
        with (root / "caddy.log").open("w") as log:
            gateway = subprocess.Popen(["caddy", "run", "--config", str(caddy_config)],
                                       env=env, stdout=log, stderr=log)
            session = requests.Session()
            session.trust_env = False
            session.headers.update({"Host": "momonong.me", "X-Forwarded-Proto": "https"})
            base = f"http://127.0.0.1:{gateway_port}/pingpong"
            deadline = time.monotonic() + 15
            try:
                while True:
                    assert gateway.poll() is None and time.monotonic() < deadline, (root / "caddy.log").read_text()
                    try:
                        if session.get(base + "/api/health", timeout=1).status_code == 200:
                            break
                    except requests.ConnectionError:
                        pass
                    time.sleep(0.05)
                apk = base + "/static/mobile/" + target.name
                anonymous = session.get(apk, timeout=5)
                anonymous_head = session.head(apk, timeout=5)
                assert (anonymous.status_code, anonymous_head.status_code) == (401, 401), (
                    anonymous.status_code, anonymous_head.status_code,
                    anonymous.headers.get("Content-Type"), anonymous.text[:180], (root / "caddy.log").read_text()[-900:],
                )
                assert anonymous.headers["Cache-Control"] == "private, no-store"
                assert anonymous.headers["CDN-Cache-Control"] == "no-store"
                assert session.get(apk, headers={"Range": "bytes=0-7"}, timeout=5).status_code == 401
                assert session.get(apk, headers={"X-Upload-Token": "test-upload-token"}, timeout=5).status_code == 401
                assert session.get(base + "/api/updates/latest.apk", timeout=5).status_code == 404
                for filename, expected in expected_feeds.items():
                    feed = session.get(base + "/static/mobile/" + filename, timeout=5)
                    assert feed.status_code == 200 and feed.content == expected
                    assert feed.headers["Cache-Control"] == feed.headers["CDN-Cache-Control"] == "no-store"
                login = session.post(base + "/api/auth/login",
                                     json={"username": "admin", "password": "test-password-123"}, timeout=5)
                assert login.status_code == 200, login.status_code
                authorized = session.get(apk, timeout=15)
                assert authorized.status_code == 200, (authorized.status_code, authorized.text[:180])
                assert authorized.headers["Cache-Control"] == "private, no-store"
                assert authorized.headers["CDN-Cache-Control"] == "no-store"
                assert authorized.headers["Vary"] == "Cookie"
                sha = hashlib.sha256(authorized.content).hexdigest()
                assert sha == hashlib.sha256(source.read_bytes()).hexdigest()
                part = session.get(apk, headers={"Range": "bytes=0-7"}, timeout=5)
                assert part.status_code == 206 and part.content == authorized.content[:8]
                cookie = session.cookies.get(settings.session_cookie_name)
                assert session.post(base + "/api/auth/logout", timeout=5).status_code == 204
                assert session.get(apk, headers={"Cookie": f"{settings.session_cookie_name}={cookie}"},
                                   timeout=5).status_code == 401
                return {"anonymous_get_head_and_range": 401, "legacy_token": 401, "revoked_session": 401,
                        "authenticated_download": 200, "authenticated_range": 206,
                        "version_code": version_code, "payload_sha256": sha, "bytes": len(authorized.content),
                        "cache_control": authorized.headers["Cache-Control"],
                        "cdn_cache_control": authorized.headers["CDN-Cache-Control"],
                        "verified_manifests": list(filenames)}
            finally:
                gateway.terminate()
                gateway.wait(timeout=10)
                backend.should_exit = True
                thread.join(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", type=Path)
    parser.add_argument("--version-code", type=int, default=10)
    parser.add_argument("--manifest-dir", type=Path, help="Verify the generated manifests unchanged through Caddy")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.version_code <= 2_147_483_647:
        parser.error("Android version code must be a positive 32-bit integer.")
    with tempfile.TemporaryDirectory(prefix="highlightcraft-apk-auth-") as temp:
        result = exercise(args.apk, Path(temp), version_code=args.version_code, manifest_dir=args.manifest_dir)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
