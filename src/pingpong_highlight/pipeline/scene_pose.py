"""Main-table body coordinates and stance statistics on sampled original frames."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline import scene_vision as vision
from pingpong_highlight.pipeline.media import MediaError
from pingpong_highlight.pipeline.models import MediaInfo

VERSION = "table-relative-pose-1"
FILENAME = "keypointrcnn_resnet50_fpn_coco-fc266e95.pth"
WEIGHT_SHA256 = "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926"
FPS, HEIGHT, WIDTH = 2, 272, 480
DIMENSION = 84
CONTEXT_SEC = 24.0


def _anchors(corners: np.ndarray) -> np.ndarray:
    transform, _ = vision.corners_to_homography(corners)
    backward = np.linalg.inv(transform)
    resize = np.array([WIDTH / vision.WIDTH, HEIGHT / vision.HEIGHT])
    anchors = []
    for index, player_end in enumerate((-0.19, 1.19)):
        ex, ey = vision.project(backward, np.array([0.0, 1.0]), np.full(2, float(index)))
        px, py = vision.project(backward, np.array(0.5), np.array(player_end))
        edge = np.stack((ex, ey), axis=-1) * resize
        size = np.linalg.norm(edge[1] - edge[0])
        center = np.array((px, py)) * resize
        if (
            not np.isfinite(center).all()
            or np.linalg.norm(center - edge.mean(axis=0)) > WIDTH * 0.3
        ):
            center = edge.mean(axis=0)
        anchors.append(np.r_[center, max(27.0, size)])
    return np.asarray(anchors)


def _players(result: dict, anchors: np.ndarray) -> np.ndarray:
    points = result["keypoints"].detach().cpu().numpy()[:, :, :2]
    certainty = result["keypoints_scores"].detach().cpu().numpy()
    scores = result["scores"].detach().cpu().numpy()
    boxes = result["boxes"].detach().cpu().numpy()
    confident = scores > 0.63
    points, certainty, scores, boxes = (
        array[confident] for array in (points, certainty, scores, boxes)
    )
    selected = np.full((2, 11), np.nan, dtype=np.float32)
    if not len(points):
        return selected
    hips = points[:, 11:13].mean(axis=1)
    shoulders = points[:, 5:7].mean(axis=1)
    hip_x = np.where(
        certainty[:, 11:13].min(axis=1) > 1.0, hips[:, 0], (boxes[:, 0] + boxes[:, 2]) / 2
    )
    delta = (hips[:, None] - anchors[None, :, :2]) / anchors[None, :, 2:3]
    cost = np.linalg.norm(delta, axis=2) - 0.15 * np.log(scores[:, None])
    assignments = sorted(
        (cost[player, side], player, side) for player in range(len(points)) for side in range(2)
    )
    players, sides = set(), set()
    for distance, player, side in assignments:
        if distance >= 1.42 or player in players or side in sides:
            continue
        players.add(player)
        sides.add(side)
        width = anchors[side, 2]
        torso = max(12.0, np.linalg.norm(shoulders[player] - hips[player]))
        elbows, wrists, ankles = (points[player, start : start + 2] for start in (7, 9, 15))
        stance = (
            np.linalg.norm(ankles[0] - ankles[1]) / torso
            if certainty[player, 15:17].min() >= 1.1 and np.all(ankles[:, 1] < HEIGHT - 3)
            else np.nan
        )
        selected[side] = [
            hip_x[player] / width,
            hips[player, 1] / width,
            np.linalg.norm(points[player, 5] - points[player, 6]) / torso,
            stance,
            *((wrists - shoulders[player]) / torso).ravel(),
            np.linalg.norm(elbows - wrists, axis=1).max() / torso,
            (boxes[player, 3] - boxes[player, 1]) / width,
            scores[player],
        ]
    return selected


class PoseDetector:
    def __init__(self, weights: Path, *, use_cuda: bool | None = None):
        import torch
        from torchvision.models.detection import keypointrcnn_resnet50_fpn

        if not weights.is_file():
            raise MediaError(f"V5 pose model is missing: {weights.name}")
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA256:
                raise MediaError("V5 pose model checksum differs from the accepted extractor")
        cuda = torch.cuda.is_available() if use_cuda is None else use_cuda
        if cuda and not torch.cuda.is_available():
            raise MediaError("V5 pose extraction was configured for CUDA but CUDA is unavailable")
        self.torch = torch
        self.device = "cuda" if cuda else "cpu"
        model = keypointrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=256,
            max_size=480,
            rpn_pre_nms_top_n_test=500,
            rpn_post_nms_top_n_test=130,
            box_detections_per_img=16,
        )
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model = model.eval().to(self.device)

    def track(
        self,
        source: Path,
        media: MediaInfo,
        corners: np.ndarray,
        windows: list[tuple[float, float]],
    ) -> np.ndarray:
        active = np.zeros(int(np.ceil(media.duration * FPS)) + 5, dtype=bool)
        for start, end in windows:
            left, right = max(0, int((start - CONTEXT_SEC) * FPS)), int((end + CONTEXT_SEC) * FPS)
            active[left : right + 1] = True
        result = np.full((len(active), 2, 11), np.nan, dtype=np.float32)
        anchors = _anchors(corners)
        images, indices = [], []

        def infer() -> None:
            batch = self.torch.as_tensor(np.stack(images), device=self.device)
            batch = batch.permute(0, 3, 1, 2).float().div_(255)
            with self.torch.inference_mode():
                predicted = self.model(list(batch))
            result[indices] = np.stack([_players(person, anchors) for person in predicted])
            images.clear()
            indices.clear()

        sequence = vision.view_frames(
            source,
            media.rotation,
            cuda=self.device == "cuda",
            width=WIDTH,
            height=HEIGHT,
            fps=FPS,
            color=True,
        )
        count = 0
        for index, frame in enumerate(sequence):
            count += 1
            if index >= len(active) or not active[index]:
                continue
            images.append(frame)
            indices.append(index)
            if len(images) == 5:
                infer()
        if images:
            infer()
        if abs(count / FPS - media.duration) > 0.75:
            raise MediaError("V5 pose frames do not cover the original recording")
        if not np.isfinite(result[:, :, 0]).any():
            raise MediaError("V5 found no supported main-table player poses")
        return result


def _stats(window: np.ndarray) -> np.ndarray:
    if not len(window):
        return np.zeros(21)
    seen = np.isfinite(window[:, 0])
    if np.count_nonzero(seen) < 4:
        return np.r_[np.zeros(20), seen.mean()]
    selected = window[seen]

    def range_of(column):
        values = column[np.isfinite(column)]
        return float(np.ptp(np.quantile(values, [0.15, 0.85]))) if len(values) >= 4 else 0.0

    def median(column):
        values = column[np.isfinite(column)]
        return float(np.median(values)) if len(values) >= 2 else 0.0

    steps = np.abs(np.diff(window[:, :2], axis=0))
    central = [*selected[:, 2:9].T, steps[:, 0], steps[:, 1], selected[:, 10]]
    return np.r_[
        [range_of(column) for column in selected[:, :10].T],
        [median(column) for column in central],
        seen.mean(),
    ]


def window(track: np.ndarray, start: float, end: float) -> np.ndarray:
    values = []
    for padding in (0.0, CONTEXT_SEC):
        left = max(0, round((start - padding) * FPS))
        right = min(len(track), round((end + padding) * FPS))
        sides = np.stack([_stats(track[left:right, side]) for side in (0, 1)])
        values.extend((sides.mean(axis=0), sides.min(axis=0)))
    return np.concatenate(values).astype(np.float32)
