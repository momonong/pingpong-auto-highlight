import io
import json
import runpy
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/deployment-data.py'


@pytest.mark.parametrize("consistency", ["online-rehearsal", "stopped-writers"])
def test_wal_backup_and_restore_preserve_media_secrets(tmp_path, consistency):
    source = tmp_path / 'source'
    source.mkdir()
    (source / '.maintenance-token').write_text('fixture-secret-only')
    (source / 'uploads').mkdir()
    media = source / 'uploads' / 'fixture.mp4'
    media.write_bytes(b'fixture-media')
    c = sqlite3.connect(source / 'state.sqlite3')
    c.executescript('''pragma journal_mode=wal;
        create table uploads(path text,size int,offset int,status text,id text);
        create table jobs(id text,upload_id text,status text,result_json text);
        create table drive_archives(upload_id text primary key,status text,drive_file_id text);
    ''')
    c.execute('insert into uploads values(?,?,?,?,?)',
              (str(media), media.stat().st_size, media.stat().st_size, 'completed', 'test'))
    c.execute("insert into jobs values('test','test','completed',null)")
    c.execute("insert into drive_archives values('test','archived','fixture-drive-file')")
    c.commit()
    archive = tmp_path / 'backup.tar'
    with archive.open('wb') as out:
        subprocess.run([sys.executable, SCRIPT, 'snapshot', '--source', source,
                        '--consistency', consistency], stdout=out,
                       check=True)
    c.close()
    dest = tmp_path / 'restored'
    result = subprocess.run([sys.executable, SCRIPT, 'restore', '--archive', archive,
                             '--destination', dest], capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert report['files_verified'] == 3
    assert report['databases']['state.sqlite3']['integrity'] == 'ok'
    assert report['databases']['state.sqlite3']['tables']['drive_archives'] == 1
    with sqlite3.connect(dest / 'data/state.sqlite3') as restored:
        assert restored.execute('select * from drive_archives').fetchone() == (
            'test', 'archived', 'fixture-drive-file'
        )
    assert (dest / 'data/.maintenance-token').read_text() == 'fixture-secret-only'
    assert (dest / 'data/uploads/fixture.mp4').read_bytes() == b'fixture-media'
    assert (dest / 'data/.maintenance-token').stat().st_mode & 0o777 == 0o600
    repeated = subprocess.run([sys.executable, SCRIPT, 'restore', '--archive', archive,
                              '--destination', dest], capture_output=True)
    assert repeated.returncode != 0


def test_inventory_checks_resumable_upload_at_confirmed_offset(tmp_path):
    from pingpong_highlight.db import Database

    inventory = runpy.run_path(str(SCRIPT))["inventory"]
    source = tmp_path / "source"
    database = Database(source / "state.sqlite3")
    final = source / "sample.mp4"
    partial = source / "sample.mp4.part"
    database.create_upload("sample", final.name, 12, "video/mp4", final)
    database.advance_upload("sample", 0, 3)
    partial.write_bytes(b"abc")
    assert inventory(source, str(source))["missing_references"] == []
    partial.write_bytes(b"a")
    assert inventory(source, str(source))["missing_references"] == [str(final)]
    partial.replace(final)
    final.write_bytes(b"abc")
    assert inventory(source, str(source))["missing_references"] == [str(final)]


def test_restore_refuses_path_traversal(tmp_path):
    archive = tmp_path / 'unsafe.tar'
    with tarfile.open(archive, 'w') as t:
        member = tarfile.TarInfo('data/../../escaped')
        member.size = 1
        t.addfile(member, io.BytesIO(b'x'))
    result = subprocess.run([sys.executable, SCRIPT, 'restore', '--archive', archive,
                             '--destination', tmp_path / 'restored'], capture_output=True)
    assert result.returncode != 0
    assert not (tmp_path / 'escaped').exists()


def test_restore_accepts_current_schema_and_still_rejects_unknown_tables(tmp_path):
    from pingpong_highlight.db import Database

    source = tmp_path / "source"
    db = source / "state.sqlite3"
    Database(db)
    for case in ("current", "unknown", "unexpected_columns"):
        with sqlite3.connect(db) as connection:
            if case == "unknown":
                connection.execute("CREATE TABLE unknown_extension (id INTEGER)")
            elif case == "unexpected_columns":
                connection.execute("DROP TABLE unknown_extension")
                connection.execute("ALTER TABLE phone_keys ADD COLUMN unexpected TEXT")
        archive = tmp_path / f"{case}.tar"
        with archive.open("xb") as out:
            subprocess.run(
                [
                    sys.executable,
                    SCRIPT,
                    "snapshot",
                    "--source",
                    source,
                    "--consistency",
                    "stopped-writers",
                ],
                stdout=out,
                check=True,
            )
        dest = tmp_path / case
        result = subprocess.run(
            [sys.executable, SCRIPT, "restore", "--archive", archive, "--destination", dest],
            capture_output=True,
        )
        report = json.loads((dest / "verification.json").read_text())
        assert report["databases"]["state.sqlite3"]["integrity"] == "ok"
        if case == "current":
            assert result.returncode == 0
            tables = report["databases"]["state.sqlite3"]["tables"]
            assert {"phone_keys", "local_batch_publications", "garmin_devices",
                    "garmin_markers", "cut_reviews", "cut_review_history"} <= tables.keys()
        else:
            assert result.returncode != 0
            assert report["incompatible_paths_or_schema"] == [
                "unknown state tables:unknown_extension"
                if case == "unknown"
                else "unexpected state columns:phone_keys"
            ]
