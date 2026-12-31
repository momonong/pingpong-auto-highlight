"""Synthetic cut metadata only. Exercise the real handlers without a server or media worker."""

import json
import sqlite3
from contextlib import closing

import pytest
from fastapi import FastAPI, HTTPException

from pingpong_highlight import cut_api, cuts, db


def review(root):
    store = db.Database(root / "state.sqlite3")
    user = store.create_user("synthetic", "unused")
    result = {
        "media": {"duration": 20},
        "candidates": [{"rally_start": 4, "rally_end": 6}],
        "editing": {"clip_pre_roll_seconds": 1, "clip_post_roll_seconds": 1},
    }
    upload, job = store.register_completed_upload(
        "source",
        "stub.mp4",
        0,
        "video/mp4",
        root / "stub.mp4",
        user_id=user.id,
        prepared_job=("job", result),
    )
    app = FastAPI()
    app.state.database = store
    cut_api.install(app, None, lambda jid, owner: (store.get_job(jid), upload), None)
    routes = {route.name: route.endpoint for route in app.routes}
    return store, job, user, routes


def edit(sheet, decision, start=3000, end=7000, clip="c1"):
    return cuts.Edit(
        generation=sheet["generation"],
        revision=sheet["revision"],
        id=clip,
        decision=decision,
        start_ms=start,
        end_ms=end,
    )


def test_same_export_different_history(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_now", lambda: "2026-01-01T00:00:00+00:00")

    def replay(decisions, trim):
        store, job, user, routes = review(tmp_path / decisions[0])
        sheet = cuts.initial_sheet(job)
        for decision, start, end, clip in [
            (decisions[0], 3000, 7000, "c1"),
            (decisions[1], 3000, 7000, "c1"),
            ("pending", 3000, 7000, "c1"),
            ("pending", 0, 8000, None),  # manual clip sorts ahead of c1
            ("pending", *trim, "m2"),
            ("pending", 0, 8000, "m2"),
            ("keep", 2500, 7100, "m2"),
            ("keep", 2400, 7200, "m2"),
        ]:
            req = edit(sheet, decision, start, end, clip)
            sheet = json.loads(routes["save"](job.id, req, user).body)
        reopened = db.Database(store.path)
        assert reopened.cut_review(job.id, sheet["generation"]) == sheet
        payload = routes["export"](job.id, user).body
        assert json.loads(payload) == sheet | {"exported_revision": None}
        history = reopened.cut_review_history(job.id, sheet["generation"])
        assert [e["revision"] for e in history] == list(range(1, 9))
        assert [e["clip_id"] for e in history] == ["c1"] * 3 + ["m2"] * 5
        assert [e["after_decision"] for e in history[:3]] == [*decisions, "pending"]
        assert [e["before_decision"] for e in history[:3]] == ["pending", *decisions]
        assert [e["revision"] for e in history if e["withdrawn"]] == [3]
        for key in ("before_decision", "before_start_ms", "before_end_ms"):
            assert history[3][key] is None
        assert (history[5]["before_start_ms"], history[5]["before_end_ms"]) == trim
        assert (history[5]["after_start_ms"], history[5]["after_end_ms"]) == (0, 8000)
        assert history[-1]["before_decision"] == history[-1]["after_decision"] == "keep"
        assert history[-1]["after_start_ms"] == 2400
        assert history[-1]["after_end_ms"] == 7200
        assert history[-1]["saved_at"] == sheet["updated_at"]
        return payload, history

    first, a = replay(("keep", "reject"), (2000, 6200))
    second, b = replay(("reject", "keep"), (2100, 6600))
    assert first == second
    assert [x["revision"] for x, y in zip(a, b, strict=True) if x != y] == [1, 2, 3, 5, 6]


def test_retry_conflict_rollback_and_render(tmp_path):
    store, job, user, routes = review(tmp_path)
    sheet = cuts.initial_sheet(job)
    key = job.id, sheet["generation"]
    req = edit(sheet, "keep")
    stale = cuts.initial_sheet(job)
    stale_change = cuts.apply_edit(stale, edit(stale, "reject"))
    first = json.loads(routes["save"](job.id, req, user).body)
    for invalid, status in [(req, 409), (edit(first, "reject", end=3100), 422)]:
        with pytest.raises(HTTPException) as exc:
            routes["save"](job.id, invalid, user)
        assert exc.value.status_code == status
    with pytest.raises(db.StateConflict):
        store.save_cut_review(job, stale, change=stale_change)

    # Fail the history insert after the snapshot upsert. Neither may commit.
    with closing(sqlite3.connect(store.path)) as con:
        con.execute("""CREATE TRIGGER fail_revision BEFORE INSERT ON cut_review_history
                       BEGIN SELECT RAISE(ABORT, 'history unavailable'); END""")
        next_req = edit(first, "keep", start=3200)
        with pytest.raises(sqlite3.IntegrityError, match="history unavailable"):
            routes["save"](job.id, next_req, user)
        assert store.cut_review(*key) == first
        assert len(store.cut_review_history(*key)) == 1
        con.execute("DROP TRIGGER fail_revision")
    saved = json.loads(routes["save"](job.id, next_req, user).body)
    store.save_cut_review(job, saved, render=True)
    assert [e["revision"] for e in store.cut_review_history(*key)] == [1, 2]


def test_upgrade_keeps_only_known_revisions(tmp_path):
    store, job, _, _ = review(tmp_path)
    old = cuts.initial_sheet(job)
    old["revision"] = 12
    old["clips"][0]["decision"] = "reject"
    key = job.id, old["generation"]
    with closing(sqlite3.connect(store.path)) as con, con:
        con.execute("DROP TABLE cut_review_history")
        con.execute(
            "INSERT INTO cut_reviews VALUES (?, ?, ?, ?, ?)",
            (*key, 12, json.dumps(old), job.updated_at),
        )
    store = db.Database(store.path)
    assert store.cut_review_history(*key) == []
    sheet = store.cut_review(*key)
    assert sheet == old
    change = cuts.apply_edit(sheet, edit(sheet, "pending"))
    store.save_cut_review(job, sheet, change=change)
    with pytest.raises(db.StateConflict):
        store.save_cut_review(job, sheet, change=change)
    (event,) = store.cut_review_history(*key)
    assert event["revision"] == 13 and event["withdrawn"]
    assert event["before_decision"] == "reject" and event["after_decision"] == "pending"
    assert store.cut_review_history(job.id, "another-generation") == []
    assert store.delete_job(job.id)
    assert store.cut_review_history(*key) == []
