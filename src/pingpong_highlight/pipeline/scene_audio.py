"""Source-aligned impact analysis with a local noise floor and recording statistics."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from pingpong_highlight.pipeline.media import MediaError

SAMPLE_RATE = 16_000
STEP = 0.02
HOP = 320
TEMPO_CONTEXT_SEC = 42.0


@dataclass(frozen=True)
class AcousticTrack:
    band_db: np.ndarray
    local_snr: np.ndarray
    region_z: np.ndarray
    peaks: np.ndarray
    peak_snr: np.ndarray
    floor_db: float
    center_db: float
    scale_db: float


def band_envelope(source: Path) -> np.ndarray:
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "2",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-af",
        "aresample=16000:async=1:first_pts=0,highpass=f=2000,lowpass=f=4000",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    levels = []
    with (
        TemporaryFile() as errors,
        subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as proc,
    ):
        assert proc.stdout is not None
        for block in iter(lambda: proc.stdout.read(HOP * 4 * 4096), b""):
            count = len(block) // (4 * HOP)
            if count:
                pcm = np.frombuffer(block, dtype="<f4", count=count * HOP).reshape(count, HOP)
                rms2 = np.mean(np.square(pcm), axis=1, dtype=np.float64)
                levels.append(10 * np.log10(rms2 + 1e-12))
        if proc.wait():
            errors.seek(0)
            raise MediaError(
                f"V5 impact-band decode failed: {errors.read(2400).decode(errors='replace')}"
            )
    if not levels:
        raise MediaError("V5 audio stream yielded no impact-band samples")
    return np.concatenate(levels).astype(np.float32)


def session_standardize(levels: list[np.ndarray]) -> list[tuple[float, float]]:
    """Pool one source-centered noise scale per recording session."""
    centers = [float(np.median(x)) for x in levels]
    samples = np.concatenate([a[::8] - c for a, c in zip(levels, centers, strict=True)])
    spread = float(np.std(np.clip(samples, *np.quantile(samples, [0.02, 0.98]))))
    return [(center, max(spread, 1.5)) for center in centers]


def local_floor(db: np.ndarray, block: int = 100, radius: int = 500) -> np.ndarray:
    points = np.arange(0, len(db), block)
    q20 = [np.quantile(db[max(0, i - radius) : i + radius + 1], 0.20) for i in points]
    return np.interp(np.arange(len(db)), points, q20)


def _impact_indices(snr: np.ndarray, db: np.ndarray, z: np.ndarray) -> np.ndarray:
    local_rise = db[2:-1] - np.minimum(db[1:-2], db[:-3])
    selected = (
        np.flatnonzero(
            (snr[2:-1] >= 9.0)
            & (z[2:-1] >= 0.35)
            & (local_rise >= 3.75)
            & (db[2:-1] >= db[1:-2])
            & (db[2:-1] > db[3:])
        )
        + 2
    )
    keep: list[int] = []
    for index in selected:
        if not keep or index - keep[-1] >= 7:
            keep.append(index)
        elif db[index] > db[keep[-1]]:
            keep[-1] = index
    return np.asarray(keep, dtype=np.int64)


def normalize(db: np.ndarray, center: float, scale: float) -> AcousticTrack:
    if db.ndim != 1 or len(db) < 4 or not np.isfinite(db).all() or scale <= 0:
        raise ValueError("Invalid recorded acoustic envelope")
    floor = local_floor(db)
    snr = db - floor
    z = (db - center) / scale
    indices = _impact_indices(snr, db, z)
    return AcousticTrack(
        db,
        snr.astype(np.float32),
        z.astype(np.float32),
        indices * STEP,
        snr[indices],
        float(np.median(floor)),
        float(center),
        float(scale),
    )


def _gaps(hits: np.ndarray) -> np.ndarray:
    intervals = np.diff(hits)
    return intervals[(intervals >= 0.17) & (intervals <= 1.25)]


def _quant(values: np.ndarray, properties: list[float]) -> np.ndarray:
    return np.quantile(values, properties) if len(values) else np.zeros(len(properties))


def section(track: AcousticTrack, left: float, right: float, duration: float) -> dict:
    window_l, window_r = (
        max(0.0, left - TEMPO_CONTEXT_SEC),
        min(duration, right + TEMPO_CONTEXT_SEC),
    )
    p1, t0, t1, p2 = np.searchsorted(track.peaks, [window_l, left, right, window_r])
    inside = track.peaks[t0:t1]
    context = (track.peaks[p1:t0], track.peaks[t1:p2])
    hit_density = len(inside) / max(right - left, STEP)
    outer_density = sum(map(len, context)) / max(left - window_l + window_r - right, STEP)
    gaps = _gaps(inside)
    baseline = np.concatenate([_gaps(x) for x in context])
    local_var = float(np.var(gaps)) if len(gaps) >= 3 else None
    baseline_var = float(np.var(baseline)) if len(baseline) >= 8 else None
    relative_variance = (
        0.0
        if local_var is None or baseline_var is None
        else float(np.log((local_var + 0.006) / (baseline_var + 0.006)))
    )
    i0, i1 = (int(np.ceil(x / STEP)) for x in (left, right))
    snr_window = track.local_snr[i0:i1]
    z_window = track.region_z[i0:i1]
    snr = _quant(track.peak_snr[t0:t1], [0.25, 0.5, 0.9])
    cue = 0.0
    if len(inside) and t0 > 0:
        cue = min(float(inside[0] - track.peaks[t0 - 1]), 8.0)
    return {
        "hits": inside,
        "density": hit_density,
        "context_density": outer_density,
        "rhythm_variance": local_var,
        "context_rhythm_variance": baseline_var,
        "relative_variance": relative_variance,
        "valid_intervals": len(gaps),
        "gap_median": float(np.median(gaps)) if len(gaps) else 0.0,
        "gap_context_median": float(np.median(baseline)) if len(baseline) else 0.0,
        "pause": cue,
        "peak_snr_quantiles": snr,
        "energy_quantiles": _quant(z_window, [0.1, 0.5, 0.9, 0.98]),
        "snr_p90": float(_quant(snr_window, [0.9])[0]),
    }
