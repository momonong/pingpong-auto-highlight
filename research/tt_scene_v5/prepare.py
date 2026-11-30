"""Run V5 original-film extraction and the archival-film V3/V4 comparison features."""

import argparse
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from pingpong_highlight.pipeline import (
    scene_audio,
    scene_cadence,
    scene_features,
    scene_pose,
    scene_vision,
)
from pingpong_highlight.pipeline.audio import analyze_audio
from pingpong_highlight.pipeline.media import probe_media
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4 import features as v4
from research.tt_scene_v5 import corpus, reference
from research.tt_v3_student import corpus as prior
from research.tt_v3_student import features as v3


def valid_cache(path: Path, identity: dict) -> bool:
    receipt = path.with_suffix(".json")
    if not (receipt.is_file() and path.is_file()):
        return False
    rec = read(receipt)
    if any(rec.get(k) != value for k, value in identity.items()) or rec["sha256"] != digest(path):
        raise ValueError(f"The original or extractor changed for the cached artifact {path.name}")
    return True


def scan_audio(source: dict, directory: Path) -> str:
    video = source["video_id"]
    target = directory / f"{video}.npz"
    identity = {"source_sha256": source["sha256"]}
    if not valid_cache(target, identity):
        trace = scene_audio.band_envelope(prior.original(source, verify_bytes=True))
        v4.save_arrays(target, db=trace)
        save(target.with_suffix(".json"), dict(identity, sha256=digest(target), samples=len(trace)))
    return video[2:10]


def scan_cadence(source: dict, directory: Path) -> str:
    video = source["video_id"]
    path = directory / f"{video}.npz"
    identity = {"source_sha256": source["sha256"], "schema": scene_cadence.VERSION}
    if not valid_cache(path, identity):
        original = prior.original(source)
        peaks = scene_cadence.impact_peaks(original, probe_media(original))
        prior.original(source)
        v4.save_arrays(path, peaks=peaks)
        save(path.with_suffix(".json"), dict(identity, sha256=digest(path), peaks=len(peaks)))
    return video[2:10]


def scan_vision(source: dict, corners: dict, directory: Path, cuda: bool) -> str:
    video = source["video_id"]
    target = directory / f"{video}.npz"
    identity = {
        "source_sha256": source["sha256"],
        "geometry": corners["corners"],
        "feature_version": "tt-scene-v5-projective-snr-1",
        "decoder": "CUDA/NVDEC" if cuda else "CPU",
    }
    if not valid_cache(target, identity):
        path = prior.original(source, verify_bytes=True)
        media = probe_media(path)
        trace = scene_vision.track(path, media.rotation, np.asarray(corners["corners"]), cuda=cuda)
        if abs(len(trace) / scene_vision.FPS - source["duration"]) > 0.55:
            raise ValueError(f"Projective optical-flow duration differs for {video}")
        if not np.isfinite(trace[:, :9]).all():
            raise ValueError(f"Nonfinite projective optical flow for {video}")
        v4.save_arrays(target, flow=trace)
        save(target.with_suffix(".json"), dict(identity, sha256=digest(target), frames=len(trace)))
    return video[2:10]


def prepare_poses(root: Path, manifest: dict, weights: Path, cuda: bool) -> None:
    import torch

    torch.set_num_threads(1)
    work = root / corpus.WORK
    cache = work / "pose"
    cache.mkdir(exist_ok=True)
    windows = read(work / "candidate_windows.json")
    records, _ = reference.labeled(root, windows)
    by_source = defaultdict(list)
    for row in records:
        by_source[row["video_id"]].append(row)
    geometry = read(work / "geometry.json")
    detector = scene_pose.PoseDetector(weights, use_cuda=cuda)
    values = {}
    for video, rows in sorted(by_source.items(), key=lambda item: len(item[1])):
        source = manifest["sources"][video]
        spans = [(r["timestamps"]["start"], r["timestamps"]["end"]) for r in rows]
        corners = geometry[video]["corners"]
        track = cache / f"{video}.npz"
        identity = {
            "source_sha256": source["sha256"],
            "schema": scene_pose.VERSION,
            "keypoint_weights_sha256": scene_pose.WEIGHT_SHA256,
            "device": detector.device,
            "calibration": corners,
            "spans": [list(span) for span in spans],
        }
        if not valid_cache(track, identity):
            media_path = prior.original(source)
            positions = detector.track(
                media_path, probe_media(media_path), np.asarray(corners), spans
            )
            prior.original(source)
            v4.save_arrays(track, positions=positions)
            save(track.with_suffix(".json"), dict(identity, sha256=digest(track)))
        with np.load(track, allow_pickle=False) as saved:
            positions = saved["positions"]
        for row, (left, right) in zip(rows, spans, strict=True):
            values[row["chunk_id"]] = scene_pose.window(positions, left, right)
        print(f"prepared pose {video[2:10]} {len(rows)} reference windows", flush=True)
    path = work / "v5_studio_pose_features.npz"
    keys = sorted(values)
    v4.save_arrays(path, ids=np.asarray(keys), values=np.stack([values[k] for k in keys]))
    save(
        path.with_suffix(".json"),
        {
            "schema": scene_pose.VERSION,
            "source_manifest_sha256": digest(work / "source_manifest.json"),
            "reference_sha256": digest(work / "merged_reference.jsonl"),
            "model_sha256": scene_pose.WEIGHT_SHA256,
            "sha256": digest(path),
            "feature_rows": len(keys),
        },
    )


def scan_legacy(source: dict, directory: Path) -> str:
    video = source["video_id"]
    path = directory / f"{video}.npz"
    identity = {"source_sha256": source["sha256"], "version": "legacy-v3-v4-original"}
    if not valid_cache(path, identity):
        original = prior.original(source)
        media = probe_media(original)
        with TemporaryDirectory(dir=directory) as tmp:
            wave = Path(tmp) / "band.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-threads",
                    "2",
                    "-i",
                    str(original),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-af",
                    "aresample=16000:async=1:first_pts=0,highpass=f=2000,lowpass=f=4000",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(wave),
                ],
                check=True,
                capture_output=True,
            )
            impacts = np.array(
                [event.time for event in analyze_audio(wave, media, sample_rate=16000).events]
            )
        global_flow = v3.motion(original, media.rotation)
        audio_t, logmel = v3.logmel(original)
        positions = v4.track(original, media.rotation)
        v4.save_arrays(
            path,
            motion=global_flow,
            audio_t=audio_t,
            logmel=logmel,
            hits=impacts,
            positions=positions,
        )
        save(path.with_suffix(".json"), dict(identity, sha256=digest(path)))
    return video[2:10]


def archived_windows(source: dict) -> list[dict]:
    duration = source["duration"]
    result = []
    for left in range(0, int(duration) - 5, 7):
        end = min(float(left + 10), duration)
        if end - left < 5:
            break
        result.append(
            {
                "chunk_id": f"{source['sha256']}_w{left:05}",
                "video_id": source["video_id"],
                "video_path": source["video_path"],
                "source_sha256": source["sha256"],
                "source_size": source["size"],
                "source_mtime_ns": source["mtime_ns"],
                "kind": "candidate",
                "timestamps": {"start": float(left), "end": end},
                "session_id": source["session_id"],
                "features_vector": {"local_score": 0.5, "sustained_bilateral_peak_sec": 0.0},
                "cluster_id": "archived-original",
                "eligible_for_training": True,
            }
        )
    return result


def assemble(root: Path, manifest: dict) -> dict:
    path = root / corpus.WORK
    fixed_plan = (path / "review_plan.json").is_file()
    if fixed_plan:
        frozen = read(path / "feature_receipt.json")
        if digest(path / "candidate_windows.json") != frozen["items_sha256"]:
            raise ValueError("The original V5 plan windows must remain immutable")
    geometry = read(path / "geometry.json")
    v3_corpus = prior.load(root)
    items = defaultdict(list)
    for item in v3_corpus["items"].values():
        items[item["video_id"]].append(item.copy())
    audio = {}
    visual = {}
    for video, source in manifest["sources"].items():
        files = {kind: path / kind / f"{video}.npz" for kind in ("audio", "vision")}
        for name, file in files.items():
            if not valid_cache(file, {"source_sha256": source["sha256"]}):
                raise ValueError(f"Original {name} timeline is missing for {video}")
        with np.load(files["audio"], allow_pickle=False) as data:
            audio[video] = data["db"]
        visual[video] = files["vision"]
        if source["origin"] == "studio_archive":
            items[video] = archived_windows(source)
    vectors, metadata, stats = {}, {}, {}
    for session, videos in manifest["sessions"].items():
        params = scene_audio.session_standardize([audio[k] for k in videos])
        for video, (center, scale) in zip(videos, params, strict=True):
            acoustic = scene_audio.normalize(audio[video], center, scale)
            with np.load(visual[video], allow_pickle=False) as data:
                flow = data["flow"]
            motion_scale = scene_features.motion_scale(flow)
            source = manifest["sources"][video]
            stats[video] = dict(
                session_id=session,
                noise_floor_dbfs=acoustic.floor_db,
                recorded_p90_dbfs=float(np.quantile(acoustic.band_db, 0.9)),
                recording_center_dbfs=center,
                pooled_session_z_scale_db=scale,
                impact_count=len(acoustic.peaks),
                table_fraction=geometry[video]["table_fraction"],
                decoder=read(visual[video].with_suffix(".json"))["decoder"],
            )
            for item in items[video]:
                key = item["chunk_id"]
                left, right = (item["timestamps"][k] for k in ("start", "end"))
                vec, details = scene_features.extract(
                    acoustic, flow, motion_scale, left, right, source["duration"]
                )
                if source["origin"] == "studio_archive":
                    evidence = 0.45 * details["opposition"] + 0.35 * np.clip(
                        details["peak_density"] / 2.6, 0, 1
                    )
                    evidence += 0.20 * np.clip((details["motion_contrast"] + 0.25), 0, 1)
                    item["features_vector"] = {
                        "local_score": float(np.clip(evidence, 0, 1)),
                        "sustained_bilateral_peak_sec": float(
                            details["bilateral_activity"] * (right - left)
                        ),
                    }
                vectors[key] = vec
                metadata[key] = details | {"local_score": item["features_vector"]["local_score"]}
            print(f"prepared {video[2:10]} {len(items[video])} candidates", flush=True)
    keys = sorted(vectors)
    if fixed_plan:
        old = read(path / "candidate_windows.json")
        revised = {row["chunk_id"]: row for rows in items.values() for row in rows}
        if old != revised:
            raise ValueError("Feature updates changed the frozen API selection windows")
        model_features = path / "v5_context_features.npz"
        v4.save_arrays(
            model_features, ids=np.asarray(keys), values=np.stack([vectors[k] for k in keys])
        )
        result = {
            "schema": scene_features.VERSION,
            "windows": len(keys),
            "parent_feature_receipt_sha256": digest(path / "feature_receipt.json"),
            "model_features_sha256": digest(model_features),
        }
        save(path / "model_feature_receipt.json", result)
        return result
    v4.save_arrays(
        path / "v5_features.npz", ids=np.asarray(keys), values=np.stack([vectors[k] for k in keys])
    )
    save(
        path / "candidate_windows.json",
        {row["chunk_id"]: row for rows in items.values() for row in rows},
    )
    save(path / "window_signals.json", metadata)
    report = {
        "schema": scene_features.VERSION,
        "windows": len(keys),
        "capture_groups": len(manifest["sessions"]),
        "source_stats": stats,
        "source_manifest_sha256": digest(path / "source_manifest.json"),
        "geometry_sha256": digest(path / "geometry.json"),
        "id_features_sha256": digest(path / "v5_features.npz"),
        "items_sha256": digest(path / "candidate_windows.json"),
        "signals_sha256": digest(path / "window_signals.json"),
    }
    save(path / "feature_receipt.json", report)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("audio", "vision", "legacy", "cadence", "pose", "assemble"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--pose-weights", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root = args.root.resolve()
    path = root / corpus.WORK
    manifest = corpus.source_manifest(root)
    if args.phase == "assemble":
        assemble(root, manifest)
        return
    if args.phase == "pose":
        weights = args.pose_weights or path / "model-cache" / scene_pose.FILENAME
        prepare_poses(root, manifest, weights, args.cuda)
        return
    sub = path / args.phase
    sub.mkdir(exist_ok=True)
    sources = list(manifest["sources"].values())
    if args.phase == "audio":

        def runner(s):
            return scan_audio(s, sub)

    elif args.phase == "cadence":

        def runner(s):
            return scan_cadence(s, sub)

    elif args.phase == "vision":
        corners = read(path / "geometry.json")

        def runner(s):
            return scan_vision(s, corners[s["video_id"]], sub, args.cuda)
    else:
        sources = [s for s in sources if s["origin"] == "studio_archive"]

        def runner(s):
            return scan_legacy(s, sub)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for done in pool.map(runner, sources):
            print("prepared", args.phase, done, flush=True)


if __name__ == "__main__":
    main()
