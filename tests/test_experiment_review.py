import hashlib
import json
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from pingpong_highlight.auth import hash_session_token
from pingpong_highlight.config import Settings
from pingpong_highlight.web import create_app


def test_review_media_and_results_are_session_owner_only(tmp_path):
    prefix = "/pingpong"
    settings = Settings(
        data_dir=tmp_path,
        upload_token="legacy-test",
        root_path=prefix,
        legacy_token_auth_enabled=True,
    )
    app = create_app(settings)
    db = app.state.database
    owner = db.create_user("review-owner", "unused")
    other = app.state.bootstrap_admin
    for user in (owner, other):
        db.create_session(
            user.id, hash_session_token(user.username), datetime.now(UTC) + timedelta(hours=1)
        )
    client = TestClient(app)
    path = prefix + "/api/experiment-review"
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"X-Upload-Token": settings.upload_token}).status_code == 401
    client.cookies.set(settings.session_cookie_name, owner.username)
    assert client.get(path).status_code == 404

    catalog = tmp_path / "experiment-review"
    media = catalog / "media"
    media.mkdir(parents=True)
    content = b"approved review media"
    key = hashlib.sha256(content).hexdigest()
    (media / (key + ".mp4")).write_bytes(content)
    index = dict(
        owner_id=owner.id,
        title="Example",
        model={},
        summary={},
        reel=dict(media=key, duration_sec=1),
        clips=[],
    )
    (catalog / "current.json").write_text(json.dumps(index))
    view = client.get(path)
    assert view.status_code == 200 and view.headers["cache-control"] == "private, no-store"
    assert "owner_id" not in view.json()
    url = view.json()["reel"]["media_url"]
    assert url.startswith(prefix + "/api/experiment-review/media/")
    partial = client.get(url, headers={"Range": "bytes=1-3"})
    assert partial.status_code == 206 and partial.content == content[1:4]
    assert partial.headers["cache-control"] == "private, no-store"
    unused = "1" * 64
    (media / (unused + ".mp4")).write_bytes(content)
    assert client.get(path + "/media/" + unused).status_code == 404

    client.cookies.set(settings.session_cookie_name, other.username)
    assert client.get(path).status_code == 403
    assert client.get(url).status_code == 403
    client.cookies.clear()
    assert client.get(url).status_code == 401



def test_recut_catalog_and_ranges_are_private_and_keep_v3_media_separate(tmp_path):
    settings = Settings(data_dir=tmp_path, upload_token="recut-test", root_path="/pingpong")
    app = create_app(settings)
    db = app.state.database
    owner = db.create_user("review-owner", "unused")
    admin = app.state.bootstrap_admin
    for user in (owner, admin):
        db.create_session(
            user.id, hash_session_token(user.username), datetime.now(UTC) + timedelta(hours=1)
        )
    client = TestClient(app)
    prefix = "/pingpong"
    route = prefix + "/api/experiment-review/recut"
    assert client.get(prefix + "/experiment/recut").status_code == 200
    assert client.get(route).status_code == 401
    client.cookies.set(settings.session_cookie_name, owner.username)
    assert client.get(route).status_code == 404

    directory = tmp_path / "experiment-review"
    media = directory / "media"
    media.mkdir(parents=True)
    reel_id, old_id, recut_id, unrelated_id = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)
    for key in (reel_id, old_id, recut_id, unrelated_id):
        (media / (key + ".mp4")).write_bytes(key.encode())
    (directory / "current.json").write_text(json.dumps(dict(
        owner_id=owner.id, title="V3", model={}, summary={},
        reel=dict(media=unrelated_id), clips=[],
    )))
    (directory / "recut.json").write_text(json.dumps(dict(
        owner_id=owner.id,
        reel=dict(media=reel_id, duration_sec=59.366667),
        samples=[dict(
            id="A01",
            reel_start_sec=0,
            original=dict(media=old_id, start=1246.244, end=1250.812),
            recut=dict(media=recut_id, start=1244.744, end=1250.812),
        )],
    )))

    view = client.get(route)
    assert view.status_code == 200 and view.headers["cache-control"] == "private, no-store"
    body = view.json()
    assert "owner_id" not in body
    assert body["reel"]["duration_sec"] == 59.366667
    for entry in (body["reel"], body["samples"][0]["original"], body["samples"][0]["recut"]):
        url = entry["media_url"]
        assert url.startswith(route + "/media/")
        partial = client.get(url, headers={"Range": "bytes=1-3"})
        assert partial.status_code == 206 and len(partial.content) == 3
        assert partial.headers["cache-control"] == "private, no-store"
    assert client.get(route + "/media/" + unrelated_id).status_code == 404
    assert client.get(prefix + "/api/experiment-review/media/" + recut_id).status_code == 404

    recut_url = body["samples"][0]["recut"]["media_url"]
    client.cookies.set(settings.session_cookie_name, admin.username)
    assert client.get(route).status_code == 403
    assert client.get(recut_url).status_code == 403
    client.cookies.clear()
    assert client.get(recut_url).status_code == 401
