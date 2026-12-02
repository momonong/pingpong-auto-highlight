"""Stage known local Studio weights and verify release wheel assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

MODEL_DIR = Path("src/pingpong_highlight/models")
MANIFEST = "studio_manifest.json"
RESNET18 = "resnet18-f37072fd.pth"
V51 = "v5_1_scene_ranker.npz"
V55 = "v5_5_scene_ranker.npz"
V51_SHA256 = "75fe22e896bb19cd08681778d098c7cfdba046b27cf1754b82ab75361e6fdbb2"


def verify(path: Path, expected: str) -> None:
    if not path.is_file():
        raise ValueError(f"Missing Studio wheel asset {path}. Run scripts/stage_studio_models.py.")
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Studio wheel asset checksum mismatch for {path}: {actual} != {expected}")


def required_assets(package_models: Path) -> dict[str, str]:
    return json.loads((package_models / MANIFEST).read_text(encoding="utf-8"))


def stage(root: Path, models_dir: Path, resnet18: Path) -> None:
    package_models = root / MODEL_DIR
    assets = required_assets(package_models)
    if (models_dir / V51).exists():
        assets[V51] = V51_SHA256
    with tempfile.TemporaryDirectory(prefix=".studio-models-", dir=root) as staging:
        pending = Path(staging)
        for name, expected in assets.items():
            source = resnet18 if name == RESNET18 else models_dir / name
            if name == V55 and not source.exists():
                source = package_models / name
            if not source.is_file():
                raise ValueError(f"Missing local Studio model {source}")
            shutil.copyfile(source, pending / name)
            verify(pending / name, expected)
        for name in assets:
            (pending / name).replace(package_models / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir", type=Path, required=True, help="Local pose and optional ranker weights"
    )
    parser.add_argument("--resnet18", type=Path, required=True, help="Local ResNet18 weight file")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        stage(root, args.models_dir, args.resnet18)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified and staged Studio wheel assets in {root / MODEL_DIR}")


if __name__ == "__main__":
    main()
else:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface

    class CustomBuildHook(BuildHookInterface):
        def initialize(self, version, build_data):
            if version == "editable":
                return
            package_models = Path(self.root) / MODEL_DIR
            for name, expected in required_assets(package_models).items():
                verify(package_models / name, expected)
            if (package_models / V51).exists():
                verify(package_models / V51, V51_SHA256)
