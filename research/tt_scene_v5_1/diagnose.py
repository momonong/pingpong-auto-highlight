"""Measure table support and occlusion on the original V5 missed and retained rallies."""

import argparse
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from pingpong_highlight.pipeline import scene_pose, scene_vision
from pingpong_highlight.pipeline.media import probe_media
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v5 import corpus
from research.tt_v3_student.corpus import jsonl, original

SESSION = "capture-day-20261128"
WORK = Path("data/experiments/tt-scene-v5-1-20261130")
SAMPLE_FPS = 2
WIDTH, HEIGHT = 480, 272


def geometry_metrics(corners: np.ndarray) -> dict:
    projection, area = scene_vision.corners_to_homography(corners)
    inverse = np.linalg.inv(projection)
    stretch = []
    for u, v in ((0.5, 0.2), (0.5, 0.5), (0.5, 0.8)):
        ux, uy = scene_vision.project(inverse, np.array([u - 0.02, u + 0.02]), np.full(2, v))
        vx, vy = scene_vision.project(inverse, np.full(2, u), np.array([v - 0.02, v + 0.02]))
        basis = np.array([[np.diff(ux)[0], np.diff(vx)[0]], [np.diff(uy)[0], np.diff(vy)[0]]])
        scales = np.linalg.svd(basis / [1.525, 2.74], compute_uv=False)
        stretch.append(float(scales[0] / scales[-1]))
    pixel_corners = corners * [WIDTH, HEIGHT]
    edges = np.linalg.norm(pixel_corners - np.roll(pixel_corners, -1, axis=0), axis=1)
    return {
        "table_fraction": area,
        "short_edge_length_ratio": float(max(edges[0], edges[2]) / min(edges[0], edges[2])),
        "aspect_at_camera": float((edges[1] + edges[3]) / (edges[0] + edges[2])),
        "metric_jacobian_axis_ratio": stretch,
    }


def original_frame(frame, result, corners, table):
    view = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (384, 216))
    candidate = scene_vision._quad_for_view(view)
    error = None
    if candidate is not None:
        variants = [
            np.roll(poly, index, axis=0)
            for poly in (candidate, candidate[::-1])
            for index in range(4)
        ]
        error = min(float(np.max(np.linalg.norm(poly - corners, axis=1))) for poly in variants)
    people = np.zeros_like(table)
    scores = result["scores"].detach().cpu().numpy()
    boxes = result["boxes"].detach().cpu().numpy()
    for x0, y0, x1, y1 in np.rint(boxes[scores > 0.63]).astype(int):
        cv2.rectangle(people, (x0, y0), (x1, y1), 1, -1)
    return {
        "auto_found_corners": error is not None,
        "corner_max_error_fraction": error,
        "corner_agreement": float(np.exp(-0.5 * (error / 0.05) ** 2)) if error is not None else 0,
        "estimated_table_occlusion": float(
            np.count_nonzero(table & people) / np.count_nonzero(table)
        ),
    }


def collect(path, media, corners, index, detector):
    table = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.fillConvexPoly(table, np.rint(corners * [WIDTH, HEIGHT]).astype(np.int32), 1)
    results = {}
    frames, indices = [], []
    torch = detector.torch

    def flush():
        tensor = torch.as_tensor(np.stack(frames), device=detector.device)
        tensor = tensor.permute(0, 3, 1, 2).float().div_(255)
        with torch.inference_mode():
            outputs = detector.model(list(tensor))
        for frame, result, idx in zip(frames, outputs, indices, strict=True):
            results[idx] = original_frame(frame, result, corners, table)
        frames.clear()
        indices.clear()

    for i, image in enumerate(
        scene_vision.view_frames(
            path,
            media.rotation,
            cuda=detector.device == "cuda",
            width=WIDTH,
            height=HEIGHT,
            fps=SAMPLE_FPS,
            color=True,
        )
    ):
        if i in index:
            frames.append(image)
            indices.append(i)
            if len(frames) == 6:
                flush()
    if frames:
        flush()
    if results.keys() != index:
        raise ValueError("11/28 original frame coverage differs from the recorded timestamps")
    return results


def run(root: Path, device: str) -> dict:
    previous = root / corpus.WORK
    manifest = corpus.source_manifest(root)
    rows = [
        row
        for row in jsonl(previous / "loso_predictions.jsonl")
        if row["session_id"] == SESSION and row["scene_type"] == "match_play"
    ]
    stages = Counter(row["v5"]["admitted"] for row in rows)
    sources = {row["video_id"] for row in rows}
    if dict(stages) != {True: 12, False: 12} or len(sources) != 1:
        raise ValueError("The frozen 11/28 V5 comparison does not match the acceptance receipt")
    source = manifest["sources"][sources.pop()]
    path = original(source, verify_bytes=True)
    media = probe_media(path)
    corners = np.asarray(read(previous / "geometry.json")[source["video_id"]]["corners"])
    dominant = []
    indices = {}
    for row in rows:
        start, end = (row["timestamps"][boundary] for boundary in ("start", "end"))
        midpoint = (start + end) * 0.5
        examples = np.linspace(start + 0.15 * (end - start), end - 0.15 * (end - start), 4)
        indices[row["chunk_id"]] = [round(x * SAMPLE_FPS) for x in examples]
        if row["v5"]["admitted"]:
            dominant.append((midpoint, row["chunk_id"]))
    pose = scene_pose.PoseDetector(
        root / "data/models" / scene_pose.FILENAME, use_cuda=device == "cuda"
    )
    measurements = collect(
        path, media, corners, {i for batch in indices.values() for i in batch}, pose
    )
    items = []
    for row in rows:
        chunks = row["chunk_id"]
        span = tuple(row["timestamps"][edge] for edge in ("start", "end"))
        anchor, anchor_id = min(dominant, key=lambda item: abs(item[0] - sum(span) / 2))
        samples = [measurements[i] | {"sample_seconds": i / SAMPLE_FPS} for i in indices[chunks]]
        items.append(
            {
                "chunk_id": chunks,
                "timestamps": row["timestamps"],
                "v5": row["v5"],
                "nearest_retained": {
                    "chunk_id": anchor_id,
                    "midpoint_distance_sec": abs(anchor - sum(span) / 2),
                },
                "samples": samples,
            }
        )
    result = {
        "session_id": SESSION,
        "source_sha256": source["sha256"],
        "v5_predictions_sha256": digest(previous / "loso_predictions.jsonl"),
        "projection": geometry_metrics(corners),
        "sampling_hz": SAMPLE_FPS,
        "device": pose.device,
        "missed": 12,
        "retained": 12,
        "cases": items,
    }
    work = root / WORK
    work.mkdir(parents=True, exist_ok=True)
    save(work / "camera_diagnosis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    result = run(args.root.resolve(), args.device)
    print(result["projection"], len(result["cases"]), flush=True)


if __name__ == "__main__":
    main()
