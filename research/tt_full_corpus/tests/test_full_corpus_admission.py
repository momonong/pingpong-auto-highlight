from pathlib import Path

import pytest

from research.tt_full_corpus import intake


@pytest.mark.parametrize("arrived", [0, 1, 2, 3, 4])
def test_only_complete_confirmed_cohort_can_start(tmp_path, monkeypatch, arrived):
    old = {"video_id": "old", "video_path": "/old", "sha256": "old", "md5": "old", "size": 1}
    rows = [
        {
            "ID": str(i),
            "Name": f"new{i}.mp4",
            "Size": i + 2,
            "Hashes": {"md5": str(i)},
            "ModTime": "recorded",
        }
        for i in range(4)
    ]
    sources = [
        old,
        *(
            {"video_id": str(i), "size": i + 2, "sha256": str(i), "md5": str(i)}
            for i in range(arrived)
        ),
    ]
    # A same-name file and correct size alone do not suffice.
    if arrived < 4:
        sources.append(
            {
                "video_id": "wrong",
                "video_path": rows[arrived]["Name"],
                "size": arrived + 2,
                "md5": "wrong checksum",
            }
        )
    monkeypatch.setattr(
        intake.local,
        "scan",
        lambda *args, **kwargs: {"sources": sources, "pending": [], "errors": []},
    )
    cohort = {"new": rows, "previously_processed": [old], "identity": "scope"}
    state, admitted = intake.admit(tmp_path, Path("/unused"), {"input_dirs": []}, cohort, 1)
    assert state["ready"] == (arrived == 4)
    assert state["new_verified"] == arrived
    assert len(admitted) == arrived + 1


def test_refuse_unconfirmed_or_missing_drive_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(intake.local, "listing", lambda *_: {})
    with pytest.raises(ValueError, match="expected the confirmed 4"):
        intake.freeze(tmp_path, tmp_path, "drive", "folder", 4)
    assert not (tmp_path / "cohort.json").exists()


def test_frozen_cohort_cannot_drop_a_film_on_restart():
    cohort = {
        "remote": "drive",
        "folder": "scope",
        "new": ["a", "b"],
        "previously_processed": ["old"],
    }
    cohort["identity"] = intake.cohort_identity(cohort)
    intake.validate_cohort(cohort)
    cohort["new"].pop()
    with pytest.raises(ValueError, match="checksum changed"):
        intake.validate_cohort(cohort)


def test_downloads_use_the_existing_authorized_inbox(tmp_path, monkeypatch):
    previous, current = tmp_path / "old-campaign", tmp_path / "new-campaign"
    (previous / "inbox").mkdir(parents=True)
    current.mkdir()
    monkeypatch.setattr(
        intake.local,
        "scan",
        lambda *a, **kw: {
            "sources": [],
            "pending": [],
            "errors": [],
        },
    )
    roots = []
    monkeypatch.setattr(
        intake.local, "sync_listed_file", lambda db, root, *args: roots.append(root)
    )
    entry = {"ID": "new", "Name": "movie.mp4", "Size": 1, "Hashes": {"md5": "new"}}
    config = {"input_dirs": [str(previous / "inbox")], "sync_from": [str(tmp_path / "Downloads")]}
    scope = {"identity": "scope", "previously_processed": [], "new": [entry]}
    state, _ = intake.admit(current, previous, config, scope, 1)
    assert roots == [previous]
    assert not state["ready"]
