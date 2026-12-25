from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

import anyio

from pingpong_highlight.pipeline.models import MediaInfo

MAX_PLAYBACK_FPS = 30.0
MP4_STREAMING_MOVFLAGS = "+faststart+negative_cts_offsets"
MAX_SELECTED_REEL_BYTES = 1024**3


class MediaError(RuntimeError):
    pass


class SceneInputUnavailable(MediaError):
    """The recording lacks an observation required by the scene model."""


class SelectedReelTooLarge(MediaError):
    pass


def _startup_info() -> tuple[int, subprocess.STARTUPINFO | None]:
    if os.name != "nt":
        return 0, None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    return subprocess.CREATE_NO_WINDOW, info


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    flags, startupinfo = _startup_info()
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=flags,
        startupinfo=startupinfo,
    )


def require_media_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise MediaError(f"Missing required media tools: {', '.join(missing)}")


def _parse_rate(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    numerator, separator, denominator = value.partition("/")
    try:
        return float(numerator) / float(denominator) if separator else float(value)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_media(path: Path) -> MediaInfo:
    require_media_tools()
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
    )
    if result.returncode != 0:
        raise MediaError(f"ffprobe could not read {path.name}: {result.stderr.strip()}")

    try:
        payload = json.loads(result.stdout)
        streams = payload.get("streams", [])
        video = next(stream for stream in streams if stream.get("codec_type") == "video")
    except (json.JSONDecodeError, StopIteration) as exc:
        raise MediaError(f"No readable video stream in {path.name}") from exc

    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    format_duration = payload.get("format", {}).get("duration")
    stream_duration = video.get("duration")
    try:
        duration = float(format_duration or stream_duration)
    except (TypeError, ValueError) as exc:
        raise MediaError(f"Video duration is unavailable for {path.name}") from exc
    if duration <= 0:
        raise MediaError(f"Video duration must be positive for {path.name}")

    rotation = 0
    for side_data in video.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = round(float(side_data["rotation"])) % 360
            break
    if not rotation:
        try:
            rotation = round(float(video.get("tags", {}).get("rotate", 0))) % 360
        except (TypeError, ValueError):
            rotation = 0

    return MediaInfo(
        path=path.resolve(),
        duration=duration,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        fps=_parse_rate(video.get("avg_frame_rate") or video.get("r_frame_rate")),
        video_codec=str(video.get("codec_name") or "unknown"),
        has_audio=audio is not None,
        audio_codec=str(audio.get("codec_name")) if audio else None,
        rotation=rotation,
        video_profile=str(video.get("profile")) if video.get("profile") else None,
        pixel_format=str(video.get("pix_fmt")) if video.get("pix_fmt") else None,
        creation_time=payload.get("format", {}).get("tags", {}).get("creation_time"),
    )


def _popen_stdout(command: list[str]) -> subprocess.Popen[bytes]:
    flags, startupinfo = _startup_info()
    return subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=flags,
        startupinfo=startupinfo,
    )


def open_audio_decoder(
    path: Path, sample_rate: int, *, audio_filter: str | None = None
) -> subprocess.Popen[bytes]:
    return _popen_stdout(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            *(["-af", audio_filter] if audio_filter else []),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )


def _video_decoder_command(
    path: Path,
    fps: float,
    frame_size: int,
    *,
    use_nvdec: bool,
) -> list[str]:
    filter_graph = (
        f"fps={fps},"
        f"scale={frame_size}:{frame_size}:force_original_aspect_ratio=decrease,"
        f"pad={frame_size}:{frame_size}:(ow-iw)/2:(oh-ih)/2:color=black,format=gray"
    )
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if use_nvdec:
        command.extend(["-hwaccel", "cuda"])
    command.extend(
        [
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            filter_graph,
            "-fps_mode",
            "cfr",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    return command


def open_video_decoder(
    path: Path,
    fps: float,
    frame_size: int,
    *,
    use_nvdec: bool = False,
) -> subprocess.Popen[bytes]:
    return _popen_stdout(_video_decoder_command(path, fps, frame_size, use_nvdec=use_nvdec))


def finish_decoder(process: subprocess.Popen[bytes], label: str) -> None:
    if process.stdout:
        process.stdout.close()
    stderr = ""
    if process.stderr:
        try:
            stderr = process.stderr.read().decode("utf-8", errors="replace")
        finally:
            process.stderr.close()
    return_code = process.wait()
    if return_code != 0:
        raise MediaError(f"FFmpeg {label} decoding failed: {stderr.strip()}")


def read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


@lru_cache(maxsize=1)
def has_nvenc() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    result = _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x320:d=0.04",
            "-frames:v",
            "1",
            "-an",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
    )
    return result.returncode == 0


def _nvidia_library_available(names: tuple[str, ...]) -> bool:
    for name in names:
        try:
            ctypes.CDLL(name)
        except OSError:
            continue
        return True
    return False


@lru_cache(maxsize=1)
def has_nvdec() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    library_names = ("nvcuvid.dll",) if os.name == "nt" else ("libnvcuvid.so.1",)
    if not _nvidia_library_available(library_names):
        return False
    result = _run(["ffmpeg", "-hide_banner", "-hwaccels"])
    accelerators = {line.strip().lower() for line in result.stdout.splitlines()}
    return result.returncode == 0 and "cuda" in accelerators


def _clip_command(
    source: Path,
    destination: Path,
    start: float,
    end: float,
    *,
    encoder: str,
    fps: float = MAX_PLAYBACK_FPS,
    width: int = 1920,
    height: int = 1080,
    use_nvdec: bool = False,
) -> list[str]:
    fps = min(max(fps, 1.0), MAX_PLAYBACK_FPS)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
    ]
    if use_nvdec:
        command.extend(["-hwaccel", "cuda"])
    command.extend(
        [
            "-ss",
            f"{start:.6f}",
            "-i",
            str(source),
            "-t",
            f"{end - start:.6f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-sn",
            "-dn",
            "-vf",
            (
                f"settb=AVTB,setpts=PTS-STARTPTS,fps={fps:g},"
                "scale=in_range=auto:out_range=tv,format=yuv420p"
            ),
            "-af",
            "asetpts=PTS-STARTPTS",
        ]
    )
    command.extend(
        _streaming_video_options(
            encoder,
            width=width,
            height=height,
            fps=fps,
        )
    )
    command.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            MP4_STREAMING_MOVFLAGS,
            str(destination),
        ]
    )
    return command


def _streaming_video_options(
    encoder: str,
    *,
    width: int,
    height: int,
    fps: float,
) -> list[str]:
    """Return bounded H.264 settings suitable for browser playback."""

    pixel_scale = max((width * height) / (1920 * 1080), 0.25)
    frame_scale = max(fps, 1.0) / MAX_PLAYBACK_FPS
    target_mbps = max(4, min(24, round(8 * pixel_scale * frame_scale)))
    maxrate_mbps = max(target_mbps + 1, min(36, round(target_mbps * 1.5)))
    buffer_mbps = maxrate_mbps * 2
    gop = max(1, round(fps * 2))
    rate_limits = [
        "-maxrate",
        f"{maxrate_mbps}M",
        "-bufsize",
        f"{buffer_mbps}M",
        "-g",
        str(gop),
        "-color_range",
        "tv",
    ]
    if encoder == "h264_nvenc":
        return [
            "-c:v",
            encoder,
            "-preset",
            "p5",
            "-cq",
            "21",
            "-rc",
            "vbr",
            "-b:v",
            f"{target_mbps}M",
            *rate_limits,
        ]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        *rate_limits,
    ]


def export_clip(source: Path, destination: Path, start: float, end: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    media = probe_media(source)
    fps = min(media.fps if media.fps > 0 else MAX_PLAYBACK_FPS, MAX_PLAYBACK_FPS)
    encoders = ["h264_nvenc", "libx264"] if has_nvenc() else ["libx264"]
    nvdec_available = has_nvdec()
    errors: list[str] = []
    for encoder in encoders:
        result = _run(
            _clip_command(
                source,
                destination,
                start,
                end,
                encoder=encoder,
                fps=fps,
                width=media.width,
                height=media.height,
                use_nvdec=encoder == "h264_nvenc" and nvdec_available,
            )
        )
        if result.returncode == 0:
            return
        destination.unlink(missing_ok=True)
        errors.append(f"{encoder}: {result.stderr.strip()}")
    raise MediaError("Could not export highlight clip. " + " | ".join(errors))


def _write_concat_manifest(clips: list[Path], manifest: Path) -> None:
    lines = []
    for clip in clips:
        escaped = clip.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def concatenate_clips(clips: list[Path], destination: Path, manifest: Path) -> None:
    if not clips:
        return
    _write_concat_manifest(clips, manifest)
    result = _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest),
            "-c",
            "copy",
            "-movflags",
            MP4_STREAMING_MOVFLAGS,
            str(destination),
        ]
    )
    if result.returncode != 0:
        destination.unlink(missing_ok=True)
        raise MediaError(f"Could not build highlight reel: {result.stderr.strip()}")


def _append_hard_cut_concat(
    filters: list[str],
    clip_count: int,
    *,
    with_audio: bool,
) -> tuple[str, str | None]:
    """Join normalized point streams without overlapping or fading boundaries."""
    if clip_count == 1:
        return "v0", "a0" if with_audio else None

    inputs = "".join(
        f"[v{index}]" + (f"[a{index}]" if with_audio else "") for index in range(clip_count)
    )
    if with_audio:
        filters.append(f"{inputs}concat=n={clip_count}:v=1:a=1[vout][aout]")
        return "vout", "aout"

    filters.append(f"{inputs}concat=n={clip_count}:v=1:a=0[vout]")
    return "vout", None


def _point_reel_command(
    clips: list[Path],
    destination: Path,
    *,
    width: int,
    height: int,
    fps: float,
    with_audio: bool,
    encoder: str,
    use_nvdec: bool = False,
    selected_audio: list[tuple[float | None, float]] | None = None,
) -> list[str]:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if selected_audio is not None:
        command.extend(["-nostdin", "-xerror", "-filter_complex_threads", "2"])
    for clip in clips:
        if use_nvdec:
            command.extend(["-hwaccel", "cuda"])
        if selected_audio is not None:
            command.extend(["-threads", "1", "-protocol_whitelist", "file", "-f", "mov"])
        command.extend(["-i", str(clip)])

    filters: list[str] = []
    fps = min(max(fps, 1.0), MAX_PLAYBACK_FPS)
    fps_value = f"{fps:.6f}"
    for index in range(len(clips)):
        filters.append(
            f"[{index}:v:0]settb=AVTB,setpts=PTS-STARTPTS,fps={fps_value},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
            "in_range=auto:out_range=tv,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,format=yuv420p[v{index}]"
        )
        if with_audio:
            audio_format = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
            if selected_audio is None:
                audio = f"[{index}:a:0]aresample=48000,{audio_format},asetpts=PTS-STARTPTS"
            else:
                offset, duration = selected_audio[index]
                if offset is None:
                    audio = "anullsrc=r=48000:cl=stereo"
                else:
                    # Anchor the first decoded audio sample to this clip's video timeline.
                    audio = (
                        f"[{index}:a:0]asetpts=PTS-STARTPTS+({offset:.6f})/TB,"
                        "aresample=48000:first_pts=0"
                    )
                audio += f",{audio_format},apad,atrim=duration={duration:.6f}"
            filters.append(f"{audio}[a{index}]")

    video_label, audio_label = _append_hard_cut_concat(
        filters,
        len(clips),
        with_audio=with_audio,
    )

    command.extend(["-filter_complex", ";".join(filters), "-map", f"[{video_label}]"])
    if with_audio and audio_label is not None:
        command.extend(["-map", f"[{audio_label}]"])
    else:
        command.append("-an")

    command.extend(
        _streaming_video_options(
            encoder,
            width=width,
            height=height,
            fps=fps,
        )
    )
    command.extend(["-pix_fmt", "yuv420p"])
    if with_audio:
        command.extend(["-c:a", "aac", "-b:a", "192k"])
    ending = ["-shortest"]
    if selected_audio is not None:
        ending = ["-threads", "2", "-fs", str(MAX_SELECTED_REEL_BYTES)]
    command.extend(
        [
            "-r",
            fps_value,
            "-movflags",
            MP4_STREAMING_MOVFLAGS,
            *ending,
            str(destination),
        ]
    )
    return command


def _validate_browser_compatible_reel(path: Path) -> None:
    media = probe_media(path)
    if media.video_codec != "h264" or media.pixel_format != "yuv420p":
        raise MediaError(
            "Reel is not browser-compatible H.264 yuv420p "
            f"(got {media.video_codec} {media.pixel_format or 'unknown pixel format'})"
        )


def build_point_reel(
    clips: list[Path],
    destination: Path,
) -> None:
    """Build a source-aspect point montage with direct cuts between points."""
    if not clips:
        return

    media = [probe_media(clip) for clip in clips]
    first = media[0]
    width = first.width - first.width % 2
    height = first.height - first.height % 2
    fps = min(first.fps if first.fps > 0 else MAX_PLAYBACK_FPS, MAX_PLAYBACK_FPS)
    if width <= 0 or height <= 0:
        raise MediaError("Point clips do not have valid output dimensions")
    with_audio = all(item.has_audio for item in media)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoders = ["h264_nvenc", "libx264"] if has_nvenc() else ["libx264"]
    nvdec_available = has_nvdec()
    errors: list[str] = []
    for encoder in encoders:
        command = _point_reel_command(
            clips,
            destination,
            width=width,
            height=height,
            fps=fps,
            with_audio=with_audio,
            encoder=encoder,
            use_nvdec=encoder == "h264_nvenc" and nvdec_available,
        )
        result = _run(command)
        if result.returncode == 0:
            try:
                _validate_browser_compatible_reel(destination)
            except MediaError as exc:
                errors.append(f"{encoder}: {exc}")
                destination.unlink(missing_ok=True)
                continue
            return
        destination.unlink(missing_ok=True)
        errors.append(f"{encoder}: {result.stderr.strip()}")
    raise MediaError("Could not build point reel. " + " | ".join(errors))


@dataclass(frozen=True, slots=True)
class _SelectedClip:
    video: dict
    audio: dict | None
    container: dict
    duration: float
    copy_signature: list[dict] | None

    def audio_offset(self) -> float | None:
        if self.audio is None:
            return None
        video_start = _media_number(self.video, "start_time")
        audio_start = _media_number(self.audio, "start_time")
        audio_duration = _media_number(self.audio, "duration")
        offset = (
            audio_start - video_start
            if video_start is not None and audio_start is not None
            else 0.0
        )
        if offset >= self.duration or (audio_duration is not None and offset + audio_duration <= 0):
            return None
        return offset


def _media_number(fields: dict, name: str) -> float | None:
    try:
        value = float(fields.get(name, ""))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _selected_timeline_aligned(clip: _SelectedClip, *, frame_tolerance: float = 0.0) -> bool:
    fields = [clip.container]
    tolerance = max(0.005, frame_tolerance)
    if clip.audio is not None:
        sample_rate = _media_number(clip.audio, "sample_rate") or 48000
        tolerance = max(tolerance, 2 * 1024 / sample_rate)
        fields.append(clip.audio)
    video_start = _media_number(clip.video, "start_time")
    if video_start is None or _media_number(clip.video, "duration") is None:
        return False
    video_end = video_start + clip.duration
    for stream in fields:
        start = _media_number(stream, "start_time")
        duration = _media_number(stream, "duration")
        if (
            start is None
            or duration is None
            or duration <= 0
            or abs(start - video_start) > tolerance
            or abs(start + duration - video_end) > tolerance
        ):
            return False
    return True


async def _run_selected_reel_command(command: list[str]) -> subprocess.CompletedProcess[bytes]:
    flags, startupinfo = _startup_info()
    return await anyio.run_process(
        command,
        stdin=subprocess.DEVNULL,
        check=False,
        creationflags=flags,
        startupinfo=startupinfo,
    )


async def render_cut_preview(source: Path, target: Path, start_ms: int, end_ms: int) -> None:
    """Low-bandwidth, seekable editing handles. Always render the final from the source."""
    gpu = await anyio.to_thread.run_sync(has_nvenc)
    decode = gpu and await anyio.to_thread.run_sync(has_nvdec)
    for encoder in (["h264_nvenc", "libx264"] if gpu else ["libx264"]):
        command = _clip_command(
            source, target, start_ms / 1000, end_ms / 1000, encoder=encoder,
            width=960, height=540, use_nvdec=encoder == "h264_nvenc" and decode,
        )
        command[1:1] = ["-threads", "1", "-filter_threads", "1"]
        command[command.index("-vf") + 1] = (
            "settb=AVTB,setpts=PTS-STARTPTS,fps=30,"
            "scale=w='min(iw,960)':h='min(ih,960)':force_original_aspect_ratio=decrease:"
            "force_divisible_by=2:out_range=tv,format=yuv420p"
        )
        command[command.index("-g") + 1] = "15"
        command[-1:-1] = ["-threads:v", "1", "-maxrate", "2600k", "-bufsize", "5200k",
                          "-b:v", "1800k", "-map_metadata", "-1"]
        result = await _run_selected_reel_command(command)
        if result.returncode == 0 and target.is_file() and target.stat().st_size:
            return
    raise MediaError("Could not encode candidate preview")


async def _probe_selected_clip(path: Path) -> _SelectedClip:
    # Matching codec initialization bytes and time bases are required for a safe stream copy.
    signature_fields = (
        "codec_type,codec_name,profile,level,width,height,pix_fmt,sample_aspect_ratio,"
        "field_order,color_range,color_space,color_transfer,color_primaries,time_base,"
        "r_frame_rate,sample_fmt,sample_rate,channels,channel_layout,extradata_hash"
    )
    result = await _run_selected_reel_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-f",
            "mov",
            "-show_entries",
            f"stream={signature_fields},start_time,duration,nb_frames:"
            "stream_side_data=rotation:format=start_time,duration",
            "-show_data_hash",
            "SHA256",
            "-of",
            "json",
            str(path),
        ]
    )
    if result.returncode != 0:
        raise MediaError("A selected clip could not be read")
    try:
        payload = json.loads(result.stdout)
        streams = payload["streams"]
        video = next(stream for stream in streams if stream["codec_type"] == "video")
        audio = next((stream for stream in streams if stream["codec_type"] == "audio"), None)
        container = payload["format"]
        duration = float(video.get("duration") or container["duration"])
        if not math.isfinite(duration) or duration <= 0 or min(video["width"], video["height"]) < 2:
            raise ValueError
    except (KeyError, StopIteration, TypeError, ValueError) as exc:
        raise MediaError("A selected clip does not contain usable video") from exc
    copy_signature = None
    expected_streams = ["video", "audio"] if audio is not None else ["video"]
    if (
        [stream["codec_type"] for stream in streams] == expected_streams
        and video.get("codec_name") == "h264"
        and video.get("pix_fmt") == "yuv420p"
        and video.get("extradata_hash")
        and (audio is None or (audio.get("codec_name") == "aac" and audio.get("extradata_hash")))
    ):
        copy_signature = [
            {
                key: value
                for key, value in stream.items()
                if key not in {"start_time", "duration", "nb_frames"}
            }
            for stream in streams
        ]
    return _SelectedClip(video, audio, container, duration, copy_signature)


async def _validate_selected_reel(
    path: Path,
    sources: list[_SelectedClip],
    *,
    stream_copy: bool,
) -> None:
    if path.stat().st_size >= MAX_SELECTED_REEL_BYTES:
        raise SelectedReelTooLarge("The selected reel exceeds the download limit")
    output = await _probe_selected_clip(path)
    duration = sum(source.duration for source in sources)
    fps = _parse_rate(output.video.get("r_frame_rate")) or MAX_PLAYBACK_FPS
    duration_tolerance = max(0.15, len(sources) * (1 / fps + 0.03))
    if (
        output.copy_signature is None
        or (output.audio is not None) != any(source.audio is not None for source in sources)
        or not _selected_timeline_aligned(output, frame_tolerance=0.0 if stream_copy else 1 / fps)
        or abs(output.duration - duration) > duration_tolerance
    ):
        raise MediaError("The generated reel does not match the selected clips")
    frame_counts = [source.video.get("nb_frames") for source in sources]
    if (
        stream_copy
        and output.video.get("nb_frames")
        and all(frame_counts)
        and int(output.video["nb_frames"]) != sum(map(int, frame_counts))
    ):
        raise MediaError("The generated reel does not contain every selected frame")


async def build_selected_reel(clips: list[Path], destination: Path) -> None:
    """Join immutable point artifacts, normally without re-encoding them."""
    require_media_tools()
    sources = [await _probe_selected_clip(clip) for clip in clips]
    first = sources[0]
    if (
        first.copy_signature is not None
        and all(
            source.copy_signature == first.copy_signature and _selected_timeline_aligned(source)
            for source in sources
        )
        and all("\n" not in str(clip) and "\r" not in str(clip) for clip in clips)
    ):
        manifest = destination.with_suffix(".ffconcat")
        _write_concat_manifest(clips, manifest)
        # AAC encoder priming can overlap at a cut. Let the MP4 muxer adjust its DTS.
        result = await _run_selected_reel_command(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-protocol_whitelist",
                "file",
                "-i",
                str(manifest),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-c",
                "copy",
                "-movflags",
                MP4_STREAMING_MOVFLAGS,
                "-fs",
                str(MAX_SELECTED_REEL_BYTES),
                str(destination),
            ]
        )
        if result.returncode == 0:
            try:
                await _validate_selected_reel(destination, sources, stream_copy=True)
            except SelectedReelTooLarge:
                raise
            except (MediaError, FileNotFoundError):
                pass
            else:
                return

    # Compatibility fallback after moving a job between exporters or hosts.
    destination.unlink(missing_ok=True)
    width, height = first.video["width"], first.video["height"]
    rotation = next((data.get("rotation", 0) for data in first.video.get("side_data_list", [])), 0)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    result = await _run_selected_reel_command(
        _point_reel_command(
            clips,
            destination,
            width=width - width % 2,
            height=height - height % 2,
            fps=_parse_rate(first.video.get("r_frame_rate")) or MAX_PLAYBACK_FPS,
            with_audio=any(source.audio is not None for source in sources),
            encoder="libx264",
            selected_audio=[(source.audio_offset(), source.duration) for source in sources],
        )
    )
    if result.returncode != 0:
        raise MediaError("The selected clips could not be joined")
    await _validate_selected_reel(destination, sources, stream_copy=False)


def _social_reel_command(
    clips: list[Path],
    destination: Path,
    *,
    width: int,
    height: int,
    fps: int,
    with_audio: bool,
    encoder: str,
    use_nvdec: bool = False,
) -> list[str]:
    fps = min(max(fps, 1), round(MAX_PLAYBACK_FPS))
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for clip in clips:
        if use_nvdec:
            command.extend(["-hwaccel", "cuda"])
        command.extend(["-i", str(clip)])

    filters: list[str] = []
    background_width = max(2, width // 2 - (width // 2) % 2)
    background_height = max(2, height // 2 - (height // 2) % 2)
    for index in range(len(clips)):
        filters.extend(
            [
                (
                    f"[{index}:v:0]settb=AVTB,setpts=PTS-STARTPTS,fps={fps},"
                    f"split=2[bgsrc{index}][fgsrc{index}]"
                ),
                (
                    f"[bgsrc{index}]scale={background_width}:{background_height}:"
                    "force_original_aspect_ratio=increase,"
                    f"crop={background_width}:{background_height},boxblur=18:2,"
                    f"scale={width}:{height},eq=brightness=-0.18:saturation=0.75[bg{index}]"
                ),
                (
                    f"[fgsrc{index}]scale={width}:{height}:"
                    f"force_original_aspect_ratio=decrease,setsar=1[fg{index}]"
                ),
                (
                    f"[bg{index}][fg{index}]overlay=(W-w)/2:(H-h)/2:shortest=1,"
                    f"scale=in_range=auto:out_range=tv,format=yuv420p[v{index}]"
                ),
            ]
        )
        if with_audio:
            filters.append(
                f"[{index}:a:0]aresample=48000,"
                "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )

    video_label, audio_label = _append_hard_cut_concat(
        filters,
        len(clips),
        with_audio=with_audio,
    )

    command.extend(["-filter_complex", ";".join(filters), "-map", f"[{video_label}]"])
    if with_audio and audio_label is not None:
        command.extend(["-map", f"[{audio_label}]"])
    else:
        command.append("-an")

    command.extend(
        _streaming_video_options(
            encoder,
            width=width,
            height=height,
            fps=float(fps),
        )
    )
    command.extend(["-pix_fmt", "yuv420p"])
    if with_audio:
        command.extend(["-c:a", "aac", "-b:a", "192k"])
    command.extend(
        [
            "-r",
            str(fps),
            "-movflags",
            MP4_STREAMING_MOVFLAGS,
            "-shortest",
            str(destination),
        ]
    )
    return command


def build_social_reel(
    clips: list[Path],
    destination: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> None:
    """Build a vertical point montage with direct cuts between points."""
    if not clips:
        return
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("Reel dimensions must be positive even numbers")
    if fps <= 0:
        raise ValueError("Reel fps must be positive")
    media = [probe_media(clip) for clip in clips]
    with_audio = all(item.has_audio for item in media)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoders = ["h264_nvenc", "libx264"] if has_nvenc() else ["libx264"]
    nvdec_available = has_nvdec()
    errors: list[str] = []
    for encoder in encoders:
        command = _social_reel_command(
            clips,
            destination,
            width=width,
            height=height,
            fps=fps,
            with_audio=with_audio,
            encoder=encoder,
            use_nvdec=encoder == "h264_nvenc" and nvdec_available,
        )
        result = _run(command)
        if result.returncode == 0:
            try:
                _validate_browser_compatible_reel(destination)
            except MediaError as exc:
                errors.append(f"{encoder}: {exc}")
                destination.unlink(missing_ok=True)
                continue
            return
        destination.unlink(missing_ok=True)
        errors.append(f"{encoder}: {result.stderr.strip()}")
    raise MediaError("Could not build social reel. " + " | ".join(errors))
