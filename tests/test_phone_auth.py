import base64
import secrets
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from pingpong_highlight.auth import hash_password
from pingpong_highlight.config import Settings
from pingpong_highlight.phone_auth import PhoneChallenges, parse_phone_key
from pingpong_highlight.web import create_app


@pytest.fixture
def server(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path,
        bootstrap_admin_password=secrets.token_urlsafe(),
        upload_token=secrets.token_urlsafe(),
        legacy_token_auth_enabled=True,
    )
    with TestClient(create_app(settings)) as client:
        yield client


def account(client):
    cfg = client.app.state.settings
    response = client.post(
        "/api/auth/login",
        json={"username": cfg.bootstrap_admin_username, "password": cfg.bootstrap_admin_password},
    )
    assert response.status_code == 200
    return response.json()["id"]


def public(key):
    return base64.b64encode(
        key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).decode()


def start(client, key, mode="login", status=200, **kwargs):
    result = client.post(
        "/api/auth/phone/start",
        json={
            "public_key": public(key),
            "mode": mode,
        },
        **kwargs,
    )
    assert result.status_code == status
    return result.json()


def finish(client, key, request):
    challenge = request["challenge"]
    proof = key.sign(b"HighlightCraft:phone:v1:" + challenge.encode(), ec.ECDSA(hashes.SHA256()))
    return client.post(
        "/api/auth/phone/finish",
        json={"challenge": challenge, "signature": base64.b64encode(proof).decode()},
    )


def test_upgrade_login_survives_cookie_expiry_but_not_logout_or_replay(server):
    key = ec.generate_private_key(ec.SECP256R1())
    start(server, key, "upgrade", 401)
    start(
        server,
        key,
        "upgrade",
        401,
        headers={"X-Upload-Token": server.app.state.settings.upload_token},
    )
    assert finish(server, key, start(server, key)).status_code == 403
    user = account(server)
    original = dict(server.cookies)
    enrollment = start(server, key, "upgrade")
    assert enrollment["approval"] is None
    assert finish(server, key, enrollment).json()["id"] == user
    with TestClient(server.app, cookies=original) as previous:
        assert previous.get("/api/auth/me").status_code == 401
    with server.app.state.database._connect() as db:
        db.execute("UPDATE sessions SET expires_at = '2000-01-01T00:00:00+00:00'")
    assert server.get("/api/auth/me").status_code == 401
    request = start(server, key)
    result = finish(server, key, request)
    assert result.json()["id"] == user
    assert "httponly" in result.headers["set-cookie"].lower()
    assert server.get("/api/updates/authorize").status_code == 204
    assert finish(server, key, request).status_code == 401
    wrong = ec.generate_private_key(ec.SECP256R1())
    assert finish(server, wrong, start(server, key)).status_code == 401
    pending = start(server, key)
    server.post("/api/auth/logout")
    assert finish(server, key, pending).status_code == 403


def test_link_needs_explicit_account_confirmation_and_can_be_revoked(server):
    key = ec.generate_private_key(ec.SECP256R1())
    request = start(server, key, "link")
    assert finish(server, key, request).status_code == 409
    approval = {"approval": request["approval"], "user_id": "0" * 32}
    path = "/api/auth/phone/approve"
    header = {"X-HighlightCraft-Phone": "approve"}
    assert server.post(path, json=approval, headers=header).status_code == 401
    user = account(server)
    assert server.post(path, json=approval, headers=header).status_code == 403
    approval["user_id"] = user
    assert server.post(path, json=approval).status_code == 403
    assert server.post(path, json=approval, headers=header).status_code == 204
    assert server.post(path, json=approval, headers=header).status_code == 410
    with TestClient(server.app) as mobile:
        assert finish(mobile, key, request).json()["id"] == user
        assert mobile.get("/api/auth/me").json()["id"] == user
        assert (
            server.post(
                "/api/auth/phone/revoke",
                headers={
                    "X-HighlightCraft-Phone": "revoke",
                },
            ).status_code
            == 204
        )
        assert mobile.get("/api/auth/me").status_code == 401
        assert finish(mobile, key, start(mobile, key)).status_code == 403
        assert server.get("/api/auth/me").status_code == 200


def test_revoke_invalidates_outstanding_approvals_but_allows_new_links(server):
    key = ec.generate_private_key(ec.SECP256R1())
    user = account(server)
    upgrade = start(server, key, "upgrade")
    link = start(server, key, "link")
    assert (
        server.post(
            "/api/auth/phone/approve",
            json={"approval": link["approval"], "user_id": user},
            headers={"X-HighlightCraft-Phone": "approve"},
        ).status_code
        == 204
    )
    assert server.post("/api/auth/phone/revoke").status_code == 403
    assert (
        server.post(
            "/api/auth/phone/revoke", headers={"X-HighlightCraft-Phone": "revoke"}
        ).status_code
        == 204
    )
    assert finish(server, key, upgrade).status_code == 403
    assert finish(server, key, link).status_code == 403
    assert finish(server, key, start(server, key, "upgrade")).json()["id"] == user


def test_password_reset_revokes_pending_and_existing_phone_grants(server):
    key = ec.generate_private_key(ec.SECP256R1())
    user = account(server)
    new_key = ec.generate_private_key(ec.SECP256R1())
    pending = start(server, new_key, "upgrade")
    assert finish(server, key, start(server, key, "upgrade")).status_code == 200
    server.app.state.database.update_user(
        user, password_hash=hash_password(secrets.token_urlsafe())
    )
    assert finish(server, new_key, pending).status_code == 403
    assert finish(server, key, start(server, key)).status_code == 403
    assert server.get("/api/auth/me").status_code == 401


def test_expired_and_malformed_phone_proofs(monkeypatch):
    store = PhoneChallenges()
    key = ec.generate_private_key(ec.SECP256R1())
    clock = 50
    monkeypatch.setattr("pingpong_highlight.phone_auth.time.monotonic", lambda: clock)
    req = store.start(parse_phone_key(public(key)), register=True, sponsor=None)
    clock += 301
    assert not store.approve(req["approval"], "unused")
    assert store.finish(req["challenge"], "wrong") is None
    for invalid in ("broken", public(ec.generate_private_key(ec.SECP384R1()))):
        with pytest.raises(ValueError):
            parse_phone_key(invalid)
