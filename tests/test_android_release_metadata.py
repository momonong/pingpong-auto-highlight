import hashlib
import json
import runpy
import subprocess
from pathlib import Path


def test_build_12_does_not_break_the_build_11_manifest(tmp_path, monkeypatch):
    packager = Path(__file__).resolve().parents[1] / "android" / "package_release.py"
    prepare_release = runpy.run_path(str(packager))["prepare_release"]
    apk = tmp_path / "signed.apk"
    apk.write_bytes(b"signed fixture")
    build_tools = tmp_path / "build-tools"
    build_tools.mkdir()
    for tool in ("apksigner", "aapt2"):
        (build_tools / tool).touch()

    def android_sdk(command, **kwargs):
        output = "package: name='me.momonong.highlightcraft' versionCode='12' versionName='0.5.1'"
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", android_sdk)
    feed = tmp_path / "feed"
    notes = ["介面全新改版", "支援折疊雙欄", "修復認證更新"]
    artifact, latest = prepare_release(apk, feed, build_tools, release_notes=notes)
    legacy = json.loads(latest.read_text())
    assert artifact.name == "highlightcraft-12.apk"
    assert legacy == {
        "packageName": "me.momonong.highlightcraft",
        "versionCode": 12,
        "versionName": "0.5.1",
        "sizeBytes": apk.stat().st_size,
        "sha256": hashlib.sha256(apk.read_bytes()).hexdigest(),
    }
    assert json.loads((feed / "latest-v2.json").read_text()) == legacy | {"releaseNotes": notes}

    # Running the same packager without notes must never leave an outdated v2 manifest.
    prepare_release(apk, feed, build_tools)
    assert json.loads((feed / "latest-v2.json").read_text()) == legacy
