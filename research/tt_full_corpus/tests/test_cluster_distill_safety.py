import os
from pathlib import Path

import pytest

from research.tt_cluster_distill import intake, labeling


def test_budget_stop_persists_for_new_media(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    ledger = labeling.Ledger(work, tmp_path / "labels.jsonl")
    monkeypatch.setattr(labeling, "CAP", 100)
    record = {
        "item": {"chunk_id": "c"},
        "model": labeling.SOL,
        "reserved_nusd": 101,
        "status": "reserved",
        "client_request_id": "not-dispatched",
    }
    with pytest.raises(labeling.BudgetReached):
        ledger.reserve(record)
    resumed = labeling.Ledger(work, tmp_path / "labels.jsonl")
    with pytest.raises(labeling.BudgetReached):
        resumed.reserve(dict(record, reserved_nusd=1, item={"chunk_id": "late"}))
    assert not list((work / labeling.JOURNAL).glob("*.json"))


def test_intake_excludes_writing_and_partial_files(tmp_path, monkeypatch):
    folder = tmp_path / "observed"
    folder.mkdir()
    movie = folder / "match.MOV"
    movie.write_bytes(b"test local file identity")
    (folder / "match.part.mp4").write_bytes(b"still copying")
    duplicate = folder / "another.MP4"
    os.link(movie, duplicate)
    monkeypatch.setattr(intake, "probe", lambda path: {"duration": 8})
    work = tmp_path / "work"
    assert intake.scan(work, [folder], settle=0)["sources"] == []
    with movie.open("ab"):
        assert intake.scan(work, [folder], settle=0)["sources"] == []
    ready = intake.scan(work, [folder], settle=0)["sources"]
    assert len(ready) == 1 and set(ready[0]["aliases"]) == {str(movie), str(duplicate)}


def test_local_sync_copies_only_the_listed_revision(tmp_path, monkeypatch):
    work = tmp_path / "work"
    inbox = work / "inbox"
    inbox.mkdir(parents=True)
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    source = downloads / "authorized.MOV"
    source.write_bytes(b"approved original bytes")
    (downloads / "unrelated.mp4").write_bytes(b"outside this study")
    md5, sha = intake.fingerprints(source)
    catalog = {
        "drive-id": {
            "ID": "drive-id",
            "Path": source.name,
            "Name": source.name,
            "Size": source.stat().st_size,
            "ModTime": "version-1",
            "Hashes": {"md5": md5},
        }
    }
    monkeypatch.setattr(intake, "probe", lambda path: {"duration": 8})
    monkeypatch.setattr(intake, "listing", lambda remote, folder: catalog)
    for _ in range(3):
        result = intake.scan(work, [inbox], "remote", "private", 0, [downloads])
    assert result["errors"] == result["pending"] == []
    assert [(row["sha256"], row["drive_file_id"]) for row in result["sources"]] == [
        (sha, "drive-id")
    ]
    copied = Path(result["sources"][0]["video_path"])
    assert copied.is_relative_to(inbox) and copied.read_bytes() == source.read_bytes()
    assert not list(inbox.rglob("unrelated.mp4"))
    result = intake.scan(work, [inbox], "remote", "private", 0, [downloads])
    assert len(result["sources"]) == 1 and result["pending"] == []
    with copied.open("ab"):
        result = intake.scan(work, [inbox], "remote", "private", 0, [downloads])
        assert result["sources"] == []
