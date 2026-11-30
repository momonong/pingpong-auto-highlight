"""Rectify the table plane and measure flow and foreground displacement in table units."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from pingpong_highlight.pipeline.media import MediaError

WIDTH, HEIGHT, FPS = 256, 144, 4
MINIMUM_TABLE_CONFIDENCE = 0.65
TABLE_SAMPLE_RATIOS = (0.08, 0.23, 0.41, 0.65, 0.82)
COLUMNS = (
    "end_a",
    "end_b",
    "court",
    "scene",
    "camera",
    "a_dx",
    "a_dy",
    "b_dx",
    "b_dy",
    "a_x",
    "a_y",
    "b_x",
    "b_y",
    "a_support",
    "b_support",
)


def corners_to_homography(corners: np.ndarray) -> tuple[np.ndarray, float]:
    import cv2

    points = np.ascontiguousarray(corners, dtype=np.float32)
    if (
        points.shape != (4, 2)
        or not np.isfinite(points).all()
        or not (points >= 0).all()
        or not (points <= 1).all()
    ):
        raise ValueError("Table geometry must contain four normalized image corners")
    area = abs(float(cv2.contourArea(points)))
    if not cv2.isContourConvex(points) or not 0.0025 <= area <= 0.33:
        raise ValueError("Table corners do not form a plausible perspective quadrilateral")
    rect = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    h = cv2.getPerspectiveTransform(np.asarray(points * [WIDTH, HEIGHT], np.float32), rect)
    if not np.isfinite(h).all() or np.linalg.cond(h) > 200_000:
        raise ValueError("Table perspective is numerically unstable")
    return h, area


def project(matrix: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    valid = np.abs(u) >= 1e-5
    scale = np.where(valid, u, np.nan)
    return (
        (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / scale,
        (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / scale,
    )


def view_frames(
    source: Path,
    rotation: int,
    *,
    cuda: bool,
    width: int = WIDTH,
    height: int = HEIGHT,
    fps: int = FPS,
    color: bool = False,
) -> Iterator[np.ndarray]:
    swapped = rotation in (90, 270)
    decode_width, decode_height = (height, width) if swapped else (width, height)
    turns = {90: ",transpose=cclock", 180: ",hflip,vflip", 270: ",transpose=clock"}
    resize = (
        f"scale_cuda={decode_width}:{decode_height}:format=nv12,hwdownload,format=nv12"
        if cuda
        else f"scale={decode_width}:{decode_height}"
    )
    pixel_format = "rgb24" if color else "gray"
    shape = (height, width, 3) if color else (height, width)
    frame_bytes = width * height * (3 if color else 1)
    hw = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if cuda else []
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-noautorotate",
        *hw,
        "-threads",
        "2",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "1",
        "-vf",
        f"{resize},fps={fps}:start_time=0{turns.get(rotation, '')},format={pixel_format}",
        "-threads",
        "1",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with (
        TemporaryFile() as errors,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors) as proc,
    ):
        assert proc.stdout is not None
        for raw in iter(lambda: proc.stdout.read(frame_bytes), b""):
            if len(raw) != frame_bytes:
                raise MediaError("Incomplete V5 image timeline")
            yield np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        if proc.wait():
            errors.seek(0)
            raise MediaError(
                f"V5 video decode failed: {errors.read(1600).decode(errors='replace')}"
            )


class TableFlow:
    def __init__(self, corners: np.ndarray):
        import cv2

        self.cv2 = cv2
        self.matrix, self.area = corners_to_homography(corners)
        grid_y, grid_x = np.mgrid[0:HEIGHT:2, 0:WIDTH:2]
        self.x = grid_x.astype(np.float32)
        self.y = grid_y.astype(np.float32)
        self.u, self.v = project(self.matrix, self.x, self.y)
        self.court = (self.u >= -0.50) & (self.u <= 1.50) & (self.v >= -0.62) & (self.v <= 1.62)
        self.sides = (self.court & (self.v < 0.33), self.court & (self.v > 0.67))
        if min(np.count_nonzero(side) for side in self.sides) < 18:
            raise ValueError("Table calibration has too few visible pixels at either playing end")
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def frame(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        flow = self.dis.calc(before, after, None)[::2, ::2]
        background = flow[~self.court]
        background = background[np.isfinite(background).all(axis=1)]
        camera = np.median(background, axis=0)
        shift = flow - camera
        illumination = self.cv2.absdiff(before, after)[::2, ::2]
        pixel_move = np.linalg.norm(shift, axis=2)
        u, v = project(self.matrix, self.x + shift[:, :, 0], self.y + shift[:, :, 1])
        du, dv = (u - self.u) * 1.525, (v - self.v) * 2.74
        vector = np.sqrt(np.square(du) + np.square(dv))
        eligible = (illumination >= 7) & (pixel_move >= 0.42) & np.isfinite(vector)
        observed = np.where(eligible, np.minimum(vector, 0.46), 0.0)
        support = []
        directions = []
        centers = []
        energies = []
        for zone in self.sides:
            active = zone & eligible
            strengths = observed[active]
            energies.append(float(observed[zone].mean()))
            support.append(float(np.count_nonzero(active) / np.count_nonzero(zone)))
            if len(strengths) >= 5 and strengths.sum() > 1e-8:
                directions.extend(
                    [np.average(axis[active], weights=strengths) for axis in (du, dv)]
                )
                centers.extend(
                    [np.average(axis[active], weights=strengths) for axis in (self.u, self.v)]
                )
            else:
                directions.extend([0.0, 0.0])
                centers.extend([np.nan, np.nan])
        return np.asarray(
            [
                *energies,
                observed[self.court].mean(),
                pixel_move.mean(),
                np.linalg.norm(camera),
                *directions,
                *centers,
                *support,
            ],
            dtype=np.float32,
        )


def track(source: Path, rotation: int, corners: np.ndarray, *, cuda: bool) -> np.ndarray:
    engine = TableFlow(corners)
    before = None
    rows = []
    for frame in view_frames(source, rotation, cuda=cuda):
        if before is None:
            row = np.zeros(len(COLUMNS), np.float32)
            row[9:13] = np.nan
        else:
            row = engine.frame(before, frame)
        rows.append(row)
        before = frame
    if len(rows) < 8:
        raise MediaError("The original has too few frames for V5 visual features")
    return np.stack(rows)


def _quad_for_view(image: np.ndarray) -> np.ndarray | None:
    import cv2

    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (75, 37, 35), (148, 255, 234))
    mask[: int(0.25 * h)] = 0
    mask[int(0.83 * h) :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    options = []
    for contour in contours:
        fraction = cv2.contourArea(contour) / (w * h)
        if not 0.009 <= fraction <= 0.16:
            continue
        hull = cv2.convexHull(contour)
        poly = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True).reshape(-1, 2)
        if len(poly) != 4:
            continue
        center = poly.mean(axis=0) / [w, h]
        if not 0.22 <= center[0] <= 0.78 or not 0.39 <= center[1] <= 0.70:
            continue
        edges = np.linalg.norm(poly - np.roll(poly, -1, axis=0), axis=1)
        # Opposite table ends have the shorter combined image edge length.
        first = int(edges[0] + edges[2] > edges[1] + edges[3])
        corners = np.roll(poly, -first, axis=0) / [w, h]
        options.append((fraction / (0.35 + abs(center[0] - 0.5)), corners))
    return max(options, key=lambda item: item[0])[1] if options else None


def _table_consensus(source: Path, duration: float) -> tuple[np.ndarray | None, int]:
    import cv2

    candidates = []
    for ratio in TABLE_SAMPLE_RATIOS:
        view = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "2",
                "-ss",
                str(duration * ratio),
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
            ],
            capture_output=True,
            check=True,
        )
        image = cv2.imdecode(np.frombuffer(view.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        polygon = _quad_for_view(image) if image is not None else None
        if polygon is not None:
            candidates.append(polygon)
    for base in candidates:
        matches = []
        for polygon in candidates:
            aligned = min(
                (np.roll(polygon, k, axis=0) for k in (0, 2)),
                key=lambda p: np.linalg.norm(p - base),
            )
            if np.max(np.linalg.norm(aligned - base, axis=1)) < 0.075:
                matches.append(aligned)
        if len(matches) >= 3:
            trusted = np.median(np.stack(matches), axis=0)
            corners_to_homography(trusted)
            return trusted, len(matches)
    return None, 0


def infer_table(source: Path, duration: float) -> np.ndarray:
    """Admit automatic geometry only when consecutive views share a plausible table."""
    corners, _ = _table_consensus(source, duration)
    if corners is None:
        raise MediaError("The V5 table perspective could not be verified on this recording")
    return corners


@dataclass(frozen=True)
class TableAssessment:
    corners: np.ndarray | None
    confidence: float
    aspect_ratio: float | None
    axis_stretch: float | None
    evidence: str

    @property
    def use_geometry(self) -> bool:
        return self.corners is not None and self.confidence >= MINIMUM_TABLE_CONFIDENCE


def assess_corners(corners: np.ndarray, support: float, evidence: str) -> TableAssessment:
    try:
        matrix, _ = corners_to_homography(corners)
        backward = np.linalg.inv(matrix)
        pixels = corners * [WIDTH, HEIGHT]
        edges = np.linalg.norm(pixels - np.roll(pixels, -1, axis=0), axis=1)
        aspect = float((edges[1] + edges[3]) / (edges[0] + edges[2]))
        ratios = []
        for v in (0.2, 0.5, 0.8):
            ux, uy = project(backward, np.array([0.48, 0.52]), np.full(2, v))
            vx, vy = project(backward, np.full(2, 0.50), np.array([v - 0.02, v + 0.02]))
            basis = np.array(
                [[ux[1] - ux[0], vx[1] - vx[0]], [uy[1] - uy[0], vy[1] - vy[0]]],
            )
            scales = np.linalg.svd(basis / [1.525, 2.74], compute_uv=False)
            ratios.append(float(scales[0] / max(scales[-1], 1e-8)))
        stretch = max(ratios)
    except (ValueError, np.linalg.LinAlgError):
        return TableAssessment(None, 0.0, None, None, "invalid-corners")
    if not np.isfinite([aspect, stretch, support]).all():
        return TableAssessment(None, 0.0, None, None, "invalid-corners")
    if not 0.25 <= aspect <= 4.0:
        return TableAssessment(corners, 0.0, aspect, stretch, "abnormal-table-aspect")
    # The two table axes are compared in image pixels per physical metre.
    # A compressed axis magnifies corner and body localization errors.
    confidence = max(0.0, min(1.0, support, 6.0 / max(stretch, 1.0)))
    return TableAssessment(corners, confidence, aspect, stretch, evidence)


def assess_table(
    source: Path, duration: float, *, known_corners: np.ndarray | None = None
) -> TableAssessment:
    if known_corners is not None:
        return assess_corners(known_corners, 1.0, "source-bound")
    try:
        corners, support = _table_consensus(source, duration)
    except (ValueError, subprocess.SubprocessError):
        corners, support = None, 0
    if corners is None:
        return TableAssessment(None, 0.0, None, None, "corner-consensus-unavailable")
    return assess_corners(corners, support / len(TABLE_SAMPLE_RATIOS), "frame-consensus")
