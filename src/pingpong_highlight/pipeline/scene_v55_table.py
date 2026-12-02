"""Find a persistent tabletop when the V5 color contour is inconclusive."""

from __future__ import annotations

import math
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import scene_vision
from pingpong_highlight.pipeline.models import MediaInfo


def _boundary_support(polygon, line_ids, lines, edge_distance):
    pixel_support, line_support = [], []
    for line_id, start, end in zip(line_ids, polygon, np.roll(polygon, -1, axis=0), strict=True):
        vector = end - start
        samples = start + np.linspace(0.06, 0.94, 20)[:, None] * vector
        x, y = np.rint(samples).astype(int).T
        pixel_support.append(np.mean(edge_distance[y, x] <= 2))
        fractions = (lines[line_id] - start) @ vector / (vector @ vector)
        line_support.append(max(0, min(fractions.max(), 1) - max(fractions.min(), 0)))
    return pixel_support, line_support


def table_surface(background):
    """Estimate four supported boundary segments on a fixed-camera background."""
    import cv2

    height, width = background.shape[:2]
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    colored = cv2.inRange(hsv, (75, 13, 38), (148, 255, 255)) != 0
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return None
    lines = detected.reshape(-1, 2, 2)
    center = lines.mean(axis=1)
    length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    valid = (
        (length >= 0.055 * width)
        & (center[:, 0] > 0.17 * width)
        & (center[:, 0] < 0.83 * width)
        & (center[:, 1] > 0.30 * height)
        & (center[:, 1] < 0.69 * height)
    )
    lines, length, center = lines[valid], length[valid], center[valid]
    horiz = np.abs(lines[:, 1, 0] - lines[:, 0, 0]) / length
    equations = np.cross(
        np.c_[lines[:, 0], np.ones(len(lines))], np.c_[lines[:, 1], np.ones(len(lines))]
    )
    equations /= length[:, None]
    order = np.argsort(-length)
    ends = order[horiz[order] > 0.9][:9]
    sides = order[horiz[order] < 0.94][:12]
    edge_distance = cv2.distanceTransform(
        255 - cv2.Canny(gray, 45, 100), cv2.DIST_L2, cv2.DIST_MASK_3
    )
    best, score = None, 0.0
    for first, second in combinations(ends, 2):
        near, far = sorted((first, second), key=lambda i: -center[i, 1])
        if not 0.08 * height <= center[near, 1] - center[far, 1] <= 0.27 * height:
            continue
        for a, b in combinations(sides, 2):
            left, right = sorted((a, b), key=lambda i: center[i, 0])
            if not 0.13 * width < center[right, 0] - center[left, 0] < 0.5 * width:
                continue
            joints = np.cross(
                equations[[near, near, far, far]], equations[[left, right, right, left]]
            )
            if np.min(np.abs(joints[:, 2])) < 0.30:
                continue
            polygon = joints[:, :2] / joints[:, 2:]
            unit = polygon / [width, height]
            if not ((unit > [0.14, 0.31]) & (unit < [0.86, 0.76])).all():
                continue
            shape = np.asarray(unit, np.float32)
            area = cv2.contourArea(shape)
            if not 0.017 < area < 0.125 or not cv2.isContourConvex(shape):
                continue
            near_width = np.linalg.norm(polygon[1] - polygon[0])
            far_width = np.linalg.norm(polygon[2] - polygon[3])
            if near_width < 0.17 * width or far_width < 0.13 * width:
                continue
            if not 1.04 < near_width / far_width < 2.8:
                continue
            boundary, extent = _boundary_support(
                polygon, (near, right, far, left), lines, edge_distance
            )
            if min(boundary) < 0.36 or min(extent) < 0.25:
                continue
            mask = np.zeros_like(gray)
            cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 1)
            interior = float(np.mean(colored[mask > 0]))
            if interior < 0.62:
                continue
            rating = 5.0 * area + 0.8 * min(boundary) + 0.5 * np.mean(boundary)
            rating += 0.13 * np.mean(extent) + 0.45 * interior
            if rating > score:
                score, best = rating, unit
    return best


def assess(source: Path, info: MediaInfo) -> scene_vision.TableAssessment:
    """Check the same four edges on two interleaved sets of original display frames."""
    import cv2

    prior = scene_vision.assess_table(source, info.duration)
    if prior.use_geometry:
        return prior
    samples = []
    try:
        for time in np.linspace(0.08, 0.88, 10) * info.duration:
            command = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "2",
                "-ss",
                str(time),
                "-i",
                str(source),
                "-frames:v",
                "1",
                "-vf",
                "scale=384:216",
                "-c:v",
                "mjpeg",
                "-threads",
                "1",
                "-f",
                "image2pipe",
                "pipe:1",
            ]
            packet = subprocess.run(command, capture_output=True, check=True).stdout
            frame = cv2.imdecode(np.frombuffer(packet, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return prior
            samples.append(frame)
    except subprocess.SubprocessError:
        return prior
    first, second = [
        table_surface(np.median(samples[offset::2], axis=0).astype(np.uint8)) for offset in (0, 1)
    ]
    if first is None or second is None:
        return prior
    difference = np.linalg.norm(first - second, axis=1).max()
    if not math.isfinite(difference) or difference > 0.07:
        return prior
    candidate = scene_vision.assess_corners((first + second) / 2, 0.85, "background-edge-consensus")
    return candidate if candidate.use_geometry else prior
