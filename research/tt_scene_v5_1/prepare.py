"""Cache resumable fallback traces and source-bound features for the five capture days."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from pingpong_highlight.pipeline import scene_audio, scene_global, scene_pose
from pingpong_highlight.pipeline.media import probe_media
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4.features import save_arrays
from research.tt_scene_v5 import corpus, prepare
from research.tt_scene_v5_1.diagnose import SESSION, WORK
from research.tt_v3_student.corpus import jsonl, original

FEATURES_FILE = "fallback_features_context.npz"


def scan(source, items, cache, detector):
    video = source["video_id"]
    path = cache / f"{video}.npz"
    spans = [[r["timestamps"]["start"], r["timestamps"]["end"]] for r in items]
    identity = {
        "source_sha256": source["sha256"],
        "schema": scene_global.TRACE_VERSION,
        "pose_weights_sha256": scene_pose.WEIGHT_SHA256,
        "device": detector.device,
        "spans": spans,
    }
    if not prepare.valid_cache(path, identity):
        media_path = original(source, verify_bytes=True)
        media = probe_media(media_path)
        trace = scene_global.track(media_path, media, [tuple(span) for span in spans], detector)
        original(source)
        save_arrays(path, motion=trace.motion, pose=trace.pose)
        save(
            path.with_suffix(".json"),
            dict(identity, sha256=digest(path), frames=len(trace.motion)),
        )
    with np.load(path, allow_pickle=False) as data:
        return scene_global.GlobalTrack(data["motion"], data["pose"])


def run(root: Path, *, cuda: bool) -> dict:
    previous = root / corpus.WORK
    work = root / WORK
    cache = work / "fallback"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = corpus.source_manifest(root)
    rows = jsonl(previous / "merged_reference.jsonl")
    windows = read(previous / "candidate_windows.json")
    labels = {r["chunk_id"] for r in rows}
    buckets = defaultdict(list)
    for key, row in windows.items():
        if key in labels or row["session_id"] == SESSION:
            buckets[row["video_id"]].append(row)
    base = read(previous / "feature_receipt.json")["source_stats"]
    detector = scene_pose.PoseDetector(
        root / "data/models" / scene_pose.FILENAME,
        use_cuda=cuda,
    )
    traces = {}
    vectors = {}
    for video in sorted(buckets, key=lambda k: manifest["sources"][k]["duration"]):
        source = manifest["sources"][video]
        batch = sorted(buckets[video], key=lambda row: row["chunk_id"])
        trace = scan(source, batch, cache, detector)
        audio_file = previous / "audio" / f"{video}.npz"
        if not prepare.valid_cache(audio_file, {"source_sha256": source["sha256"]}):
            raise ValueError("Missing verified audio input for the fallback")
        with np.load(audio_file, allow_pickle=False) as data:
            acoustic = scene_audio.normalize(
                data["db"],
                base[video]["recording_center_dbfs"],
                base[video]["pooled_session_z_scale_db"],
            )
        scale, angles, travel = scene_global.prepare(trace)
        for row in batch:
            start, end = (row["timestamps"][bound] for bound in ("start", "end"))
            vectors[row["chunk_id"]] = scene_global.window(
                acoustic, trace, scale, start, end, source["duration"], angles, travel
            )
        traces[video] = read(cache / f"{video}.json")["sha256"]
        print(video[2:10], len(batch), "fallback windows", flush=True)
    names = sorted(vectors)
    target = work / FEATURES_FILE
    save_arrays(target, ids=np.asarray(names), values=np.stack([vectors[k] for k in names]))
    receipt = {
        "schema": scene_global.VERSION,
        "sha256": digest(target),
        "trace_sha256": traces,
        "reference_sha256": digest(previous / "merged_reference.jsonl"),
        "feature_windows": len(names),
    }
    save(target.with_suffix(".json"), receipt)
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    print(run(args.root.resolve(), cuda=not args.cpu), flush=True)


if __name__ == "__main__":
    main()
