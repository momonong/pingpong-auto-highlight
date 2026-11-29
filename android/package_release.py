"""以已簽署且已驗證的 HighlightCraft APK 產生靜態更新檔。"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

PACKAGE_NAME = "me.momonong.highlightcraft"
MAX_APK_BYTES = 128 * 1024 * 1024
APK_PACKAGE = re.compile(
    r"^package: name='([^']+)' versionCode='([0-9]+)' versionName='(.*?)'"
    r"(?= platformBuildVersionName=| platformBuildVersionCode=| compileSdkVersion=|$)",
    re.MULTILINE,
)


def fingerprint(apk: Path, copy_to: Path | None = None) -> tuple[int, str]:
    sha256 = hashlib.sha256()
    size = 0
    with apk.open("rb") as source:
        output = copy_to.open("wb") if copy_to is not None else None
        try:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                size += len(chunk)
                if size > MAX_APK_BYTES:
                    raise ValueError("APK 超過 128 MiB。")
                sha256.update(chunk)
                if output is not None:
                    output.write(chunk)
        finally:
            if output is not None:
                output.close()
    if not size:
        raise ValueError("APK 是空檔。")
    return size, sha256.hexdigest()


def sdk_tool(build_tools: Path, tool: str) -> Path:
    suffix = "" if os.name != "nt" else ".exe" if tool == "aapt2" else ".bat"
    found = (build_tools / (tool + suffix)).resolve()
    if not found.is_file():
        raise ValueError("找不到 Android SDK 工具 " + str(found))
    return found


def prepare_release(apk: Path, output_dir: Path, build_tools: Path) -> tuple[Path, Path]:
    apksigner = sdk_tool(build_tools, "apksigner")
    aapt2 = sdk_tool(build_tools, "aapt2")
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".release-", dir=output_dir) as directory:
        stage = Path(directory)
        staged_apk = stage / "candidate.apk"
        size, digest = fingerprint(apk, staged_apk)
        subprocess.run([apksigner, "verify", staged_apk], check=True)
        badging = subprocess.run(
            [aapt2, "dump", "badging", staged_apk],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        package = APK_PACKAGE.search(badging)
        if package is None or package[1] != PACKAGE_NAME:
            raise ValueError("APK 的套件名稱必須為 " + PACKAGE_NAME)
        code = int(package[2])
        name = package[3]
        if not (1 <= code <= 2_147_483_647):
            raise ValueError("APK 的 versionCode 超出範圍。")
        if (
            not name.strip()
            or len(name.encode("utf-16-le")) > 128
            or any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in name)
        ):
            raise ValueError("APK 的 versionName 無效。")

        staged_feed = stage / "latest.json"
        feed = {
            "packageName": PACKAGE_NAME,
            "versionCode": code,
            "versionName": name,
            "sizeBytes": size,
            "sha256": digest,
        }
        staged_feed.write_text(
            json.dumps(feed, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        artifact = output_dir / f"highlightcraft-{code}.apk"
        latest = output_dir / "latest.json"
        try:
            os.link(staged_apk, artifact)
        except FileExistsError:
            if artifact.is_symlink() or fingerprint(artifact) != (size, digest):
                message = f"versionCode {code} 已對應不同的 APK，請提高 versionCode。"
                raise ValueError(message) from None
        os.replace(staged_feed, latest)
    return artifact, latest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", type=Path, help="已簽署的 HighlightCraft APK")
    parser.add_argument("output_dir", type=Path, help="供 /static/mobile/ 使用的本機輸出目錄")
    parser.add_argument(
        "--build-tools",
        type=Path,
        required=True,
        help="Android SDK build-tools 版本目錄",
    )
    args = parser.parse_args()
    try:
        artifact, feed = prepare_release(args.apk, args.output_dir, args.build_tools)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"無法驗證 APK 或讀取套件資訊（{Path(error.cmd[0]).name}）。\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(artifact)
    print(feed)


if __name__ == "__main__":
    main()
