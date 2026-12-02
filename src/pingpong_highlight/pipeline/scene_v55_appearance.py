"""Native-PTS RGB sampling and frozen two-player appearance measurements."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from pingpong_highlight.pipeline.media import MediaError, SceneInputUnavailable
from pingpong_highlight.pipeline.models import MediaInfo

FILENAME = "resnet18-f37072fd.pth"
WEIGHT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
SAMPLE_COUNT, CROP_SIZE = 10, 160
DECODE_W, DECODE_H = 960, 544
MAX_SEEK_GAP_S = 1.75
EPS = 1e-8
NAMES = (
    "near_change_p50",
    "near_change_p90",
    "near_change_peak_share",
    "near_return_p50",
    "near_return_p90",
    "near_early_late_change_diff",
    "far_change_p50",
    "far_change_p90",
    "far_change_peak_share",
    "far_return_p50",
    "far_return_p90",
    "far_early_late_change_diff",
    "pair_coactive_p90",
    "pair_change_balance",
    "pair_zero_lag_corr",
    "pair_lag_one_max_corr",
    "pair_lag_one_asymmetry",
    "pair_return_overlap",
)


def crop_bounds(anchors):
    boxes = []
    for hip_x, hip_y, height, spread_x, _ in anchors:
        radius_x = max(0.52 * height, min(0.80 * spread_x, 0.70 * height))
        left = max(0, round(2 * (hip_x - radius_x)))
        right = min(DECODE_W, round(2 * (hip_x + radius_x)))
        top = max(0, round(2 * (hip_y - 0.72 * height)))
        bottom = min(DECODE_H, round(2 * (hip_y + 0.12 * height)))
        if min(right - left, bottom - top) < 25:
            raise SceneInputUnavailable("V5.5 appearance has insufficient upper-body crop support")
        boxes.append((left, top, right, bottom))
    return boxes


def correlation(left, right):
    left = left - left.mean()
    right = right - right.mean()
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / scale) if scale > EPS else 0.0


def summarize(vectors):
    side_features = []
    steps = []
    returns = []
    for side in vectors.transpose(1, 0, 2):
        adjacent = np.maximum(0.0, 1.0 - np.sum(side[:-1] * side[1:], axis=1))
        two_step = np.maximum(0.0, 1.0 - np.sum(side[:-2] * side[2:], axis=1))
        return_contrast = np.maximum(0.0, (adjacent[:-1] + adjacent[1:]) / 2.0 - two_step)
        middle, peak = np.quantile(adjacent, (0.50, 0.90))
        ret_middle, ret_peak = np.quantile(return_contrast, (0.50, 0.90))
        early_late = adjacent[-3:].mean() - adjacent[:3].mean()
        side_features.extend(
            (middle, peak, peak / (peak + middle + EPS), ret_middle, ret_peak, early_late)
        )
        steps.append(adjacent)
        returns.append(return_contrast)
    near, far = steps
    near_median = np.median(near)
    far_median = np.median(far)
    near_leads = correlation(near[:-1], far[1:])
    far_leads = correlation(far[:-1], near[1:])
    return np.array(
        [
            *side_features,
            np.quantile(np.minimum(near, far), 0.9),
            min(near_median, far_median) / (max(near_median, far_median) + EPS),
            correlation(near, far),
            max(near_leads, far_leads),
            abs(near_leads - far_leads),
            np.mean(np.minimum(*returns)),
        ],
        dtype=np.float32,
    )


def _native_samples(container, stream, frames, bounds, rotation):
    from PIL import Image

    fractions = (np.arange(SAMPLE_COUNT, dtype=np.float64) + 0.5) / SAMPLE_COUNT
    targets = frames[:, :1] + (frames[:, 1:] - frames[:, :1]) * fractions
    requests = sorted(
        (float(target), row, sample)
        for row, values in enumerate(targets)
        for sample, target in enumerate(values)
    )
    base = stream.time_base
    if base is None or base <= 0:
        raise MediaError("V5.5 appearance has no native video time base")
    # Demuxers report original PTS. Align to FFmpeg's timeline for source clips.
    origin = (
        float(container.start_time) / 1_000_000
        if container.start_time is not None
        else float((stream.start_time or 0) * base)
    )
    pixels = np.empty((len(frames), SAMPLE_COUNT, 2, CROP_SIZE, CROP_SIZE, 3), np.uint8)
    times = np.empty(targets.shape, dtype=np.float64)
    turn = {
        90: Image.Transpose.ROTATE_90,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_270,
    }.get(rotation)
    width, height = (DECODE_H, DECODE_W) if rotation in (90, 270) else (DECODE_W, DECODE_H)
    current = 0
    while current < len(requests):
        end = current + 1
        while end < len(requests) and requests[end][0] - requests[end - 1][0] <= MAX_SEEK_GAP_S:
            end += 1
        container.seek(
            math.floor((requests[current][0] + origin) / base), stream=stream, backward=True
        )
        decoded = container.decode(stream)
        try:
            for frame in decoded:
                if frame.pts is None:
                    continue
                seconds = float(frame.pts * base) - origin
                if seconds < requests[current][0]:
                    continue
                picture = frame.to_image(width=width, height=height)
                if turn is not None:
                    picture = picture.transpose(turn)
                crops = [
                    np.asarray(
                        picture.crop(box).resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
                    )
                    for box in bounds
                ]
                while current < end and requests[current][0] <= seconds:
                    _, row, sample = requests[current]
                    pixels[row, sample] = crops
                    times[row, sample] = seconds
                    current += 1
                if current == end:
                    break
        finally:
            decoded.close()
        if current != end:
            raise MediaError("V5.5 appearance window lacks a required original video frame")
    delay = times - targets
    if (
        np.any(delay > 0.10)
        or np.any(times >= frames[:, 1:])
        or np.any(np.diff(times, axis=1) <= 0)
    ):
        raise SceneInputUnavailable(
            "V5.5 appearance requires ten distinct in-window frames within 100 ms"
        )
    return pixels, times, float(delay.max())


def _encode(model, pixels, device):
    import torch
    from torch.nn import functional as nnf

    flat = pixels.reshape(-1, CROP_SIZE, CROP_SIZE, 3)
    out = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    batch_size = 80 if device == "cuda" else 24
    with torch.inference_mode():
        for batch in np.array_split(flat, math.ceil(len(flat) / batch_size)):
            tensor = torch.as_tensor(batch, device=device).permute(0, 3, 1, 2).float().div_(255)
            x = (tensor - mean) / std
            x = model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x)))))
            x = model.layer3(model.layer2(x))
            x = nnf.adaptive_avg_pool2d(x, (2, 2)).flatten(1)
            out.append(nnf.normalize(x, dim=1).cpu().numpy())
    return np.concatenate(out).reshape(*pixels.shape[:3], -1)


def measure(source: Path, info: MediaInfo, spans, anchors, weights: Path, device: str):
    if not weights.is_file():
        raise MediaError(f"V5.5 appearance model is missing: {weights.name}")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA256:
            raise MediaError("V5.5 appearance model checksum differs from the frozen extractor")
    try:
        import av
        import torch
        from torchvision import models
    except ImportError as error:
        raise MediaError(
            "V5.5 appearance extraction requires PyAV, Pillow, Torch and TorchVision"
        ) from error

    model = models.resnet18(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model = model.eval().requires_grad_(False).to(device)
    bounds = crop_bounds(anchors)
    spans = np.asarray(spans, dtype=np.float64)
    descriptors, sample_times, maximum_delay = [], [], 0.0
    try:
        with av.open(str(source), mode="r") as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 2
            stream.thread_type = "FRAME"
            for left in range(0, len(spans), 12):
                pixels, times, delay = _native_samples(
                    container, stream, spans[left : left + 12], bounds, info.rotation
                )
                descriptors.extend(summarize(item) for item in _encode(model, pixels, device))
                sample_times.extend(times.tolist())
                maximum_delay = max(maximum_delay, delay)
    except av.error.FFmpegError as error:
        raise MediaError(
            f"V5.5 appearance could not decode native video frames: {error}"
        ) from error
    return np.stack(descriptors), {
        "appearance_crop_near_far_960x544": bounds,
        "appearance_original_pts_samples": len(spans) * SAMPLE_COUNT,
        "appearance_original_pts_times_s": sample_times,
        "appearance_maximum_pts_delay_s": maximum_delay,
    }
