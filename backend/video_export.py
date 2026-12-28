"""Mobile-instant-play MP4 export normalization for Drawing Studio.

ComfyUI's SaveVideo emits high-bitrate H.264 (often >25 Mbps at CRF 12-15) with
sRGB transfer tags (iec61966-2-1), long GOPs, non-16-aligned vertical heights
(e.g. 1080x1890), 32 kHz AAC, and trailing moov atoms, which fail hardware
decoding or stall 2 MiB inline buffers on mobile players (such as Raft Android).

This module provides a single authoritative mobile-playback encoding contract:
H.264 High@L4.1 (L4.2 when >1080p30 macroblock rate), yuv420p, strict BT.709
color metadata (setparams filter + container/VUI tags), even width and
16-aligned height via zero-scale crop, 2-second fixed GOP, VBV-capped bitrate
(8M/16M so a 2s GOP fits inside 2 MiB inline buffers), 48 kHz AAC-LC, and
+faststart moov placement.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

DEFAULT_VIDEO_CRF = 19
MOBILE_MAXRATE = "8M"
MOBILE_BUFSIZE = "16M"
MOBILE_MAX_COMPLIANT_BITRATE_BPS = 9_500_000
MOBILE_AUDIO_SAMPLE_RATE = 48000
MOBILE_AUDIO_BITRATE = "128k"
MOBILE_MAX_GOP_SECONDS = 2.5
L41_MAX_MACROBLOCKS_PER_SEC = 245_760


@dataclass(frozen=True)
class VideoStreamSpec:
    width: int
    height: int
    fps: float
    duration: float
    bit_rate: int
    codec_name: str
    profile: str
    level: int
    pix_fmt: str
    color_primaries: str
    color_transfer: str
    color_space: str
    color_range: str
    has_audio: bool
    audio_codec: str
    audio_sample_rate: int


def align_mobile_dimensions(width: int, height: int) -> tuple[int, int]:
    """Crop at most 1px width / 15px height so vertical heights align to 16px macroblocks without scaling blur."""
    aligned_w = max(2, (int(width) // 2) * 2)
    raw_h = int(height)
    aligned_h = (raw_h // 16) * 16 if raw_h >= 16 else max(2, (raw_h // 2) * 2)
    return aligned_w, aligned_h


def select_h264_level(width: int, height: int, fps: float) -> str:
    """Use High@L4.1 for <=1080p30 (max Android compatibility), promoting to L4.2 only for high-fps streams like 1080p60."""
    macroblocks_per_frame = ((int(width) + 15) // 16) * ((int(height) + 15) // 16)
    return "4.2" if (macroblocks_per_frame * float(fps)) > L41_MAX_MACROBLOCKS_PER_SEC else "4.1"


def has_faststart_moov(mp4_path: Path) -> bool:
    """Check top-level ISO BMFF box order to verify moov precedes mdat (+faststart)."""
    try:
        with Path(mp4_path).open("rb") as fh:
            while True:
                header = fh.read(8)
                if len(header) < 8:
                    return False
                box_size, box_type = struct.unpack(">I4s", header)
                if box_type == b"moov":
                    return True
                if box_type == b"mdat":
                    return False
                if box_size == 1:
                    ext = fh.read(8)
                    if len(ext) < 8:
                        return False
                    box_size = struct.unpack(">Q", ext)[0]
                    payload_skip = box_size - 16
                elif box_size == 0:
                    return False
                else:
                    payload_skip = box_size - 8
                if payload_skip < 0:
                    return False
                fh.seek(payload_skip, os.SEEK_CUR)
    except OSError:
        return False


def _parse_fps(rate_text: str | None) -> float:
    raw = str(rate_text or "24/1")
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        den = float(den_s)
        fps = float(num_s) / den if den else 24.0
    else:
        fps = float(raw)
    return fps if 0 < fps <= 240 else 24.0


def probe_video_streams(mp4_path: Path) -> VideoStreamSpec:
    """Read video/audio codec, geometry, color tags, and container bitrate once via ffprobe."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration,bit_rate:stream=codec_type,codec_name,profile,level,pix_fmt,width,height,r_frame_rate,color_primaries,color_transfer,color_space,color_range,sample_rate",
            "-of", "json", str(mp4_path),
        ],
        capture_output=True, text=True, timeout=30, check=True,
    )
    parsed = json.loads(probe.stdout)
    streams = parsed.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"文件不含视频流: {mp4_path}")
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = parsed.get("format") or {}
    return VideoStreamSpec(
        width=int(vstream["width"]),
        height=int(vstream["height"]),
        fps=_parse_fps(vstream.get("r_frame_rate")),
        duration=float(fmt.get("duration") or 0.0),
        bit_rate=int(fmt.get("bit_rate") or 0),
        codec_name=str(vstream.get("codec_name") or "").lower(),
        profile=str(vstream.get("profile") or ""),
        level=int(vstream.get("level") or 0),
        pix_fmt=str(vstream.get("pix_fmt") or "").lower(),
        color_primaries=str(vstream.get("color_primaries") or "").lower(),
        color_transfer=str(vstream.get("color_transfer") or "").lower(),
        color_space=str(vstream.get("color_space") or "").lower(),
        color_range=str(vstream.get("color_range") or "").lower(),
        has_audio=astream is not None,
        audio_codec=str(astream.get("codec_name") or "").lower() if astream else "",
        audio_sample_rate=int(astream.get("sample_rate") or 0) if astream else 0,
    )


def _max_keyframe_interval_seconds(mp4_path: Path, duration: float) -> float:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-skip_frame", "nokey", "-show_entries", "frame=pts_time",
            "-of", "csv=p=0", str(mp4_path),
        ],
        capture_output=True, text=True, timeout=30, check=True,
    )
    times = []
    for line in probe.stdout.splitlines():
        token = line.strip().split(",", 1)[0]
        if not token or token == "N/A":
            continue
        try:
            times.append(float(token))
        except ValueError:
            continue
    if not times:
        return duration
    max_gap = max((times[i + 1] - times[i] for i in range(len(times) - 1)), default=0.0)
    tail_gap = max(0.0, duration - times[-1])
    return max(max_gap, tail_gap)


def is_mobile_playback_compliant(mp4_path: Path, *, target_fps: int | None = None) -> bool:
    """Return True only when an MP4 already satisfies every mobile-instant-play invariant."""
    spec = probe_video_streams(mp4_path)
    expected_w, expected_h = align_mobile_dimensions(spec.width, spec.height)
    max_level = 42 if select_h264_level(spec.width, spec.height, spec.fps) == "4.2" else 41
    if (
        spec.codec_name != "h264"
        or spec.profile != "High"
        or spec.level <= 0
        or spec.level > max_level
        or spec.pix_fmt != "yuv420p"
        or spec.width != expected_w
        or spec.height != expected_h
        or spec.color_primaries != "bt709"
        or spec.color_transfer != "bt709"
        or spec.color_space != "bt709"
        or spec.color_range != "tv"
        or spec.bit_rate <= 0
        or spec.bit_rate > MOBILE_MAX_COMPLIANT_BITRATE_BPS
    ):
        return False
    if target_fps is not None and abs(spec.fps - float(target_fps)) > 0.05:
        return False
    if spec.has_audio and (spec.audio_codec != "aac" or spec.audio_sample_rate != MOBILE_AUDIO_SAMPLE_RATE):
        return False
    if not has_faststart_moov(mp4_path):
        return False
    if spec.duration > MOBILE_MAX_GOP_SECONDS:
        if _max_keyframe_interval_seconds(mp4_path, spec.duration) > MOBILE_MAX_GOP_SECONDS:
            return False
    return True


def build_mobile_vf_chain(*, width: int, height: int, target_fps: int | None = None) -> str:
    """Build ffmpeg -vf chain forcing 16px-aligned height crop and BT.709 frame metadata."""
    filters = []
    if target_fps is not None:
        filters.append(f"fps={int(target_fps)}")
    aligned_w, aligned_h = align_mobile_dimensions(width, height)
    if aligned_w != int(width) or aligned_h != int(height):
        filters.append(f"crop={aligned_w}:{aligned_h}")
    # setparams is required inside the filter graph; container color_* flags alone preserve sRGB iec61966-2-1.
    filters.append("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
    return ",".join(filters)


def build_mobile_encode_args(
    *, crf: int, fps: float, width: int, height: int, has_audio: bool,
) -> list[str]:
    """Build shared libx264 + AAC + faststart arguments used by both archive and concat."""
    aligned_w, aligned_h = align_mobile_dimensions(width, height)
    gop = max(24, int(round(float(fps) * 2)))
    h264_level = select_h264_level(aligned_w, aligned_h, fps)
    args = [
        "-c:v", "libx264", "-preset", "medium",
        "-profile:v", "high", "-level:v", h264_level,
        "-pix_fmt", "yuv420p",
        "-crf", str(int(crf)), "-maxrate", MOBILE_MAXRATE, "-bufsize", MOBILE_BUFSIZE,
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
    ]
    if has_audio:
        args += ["-c:a", "aac", "-ar", str(MOBILE_AUDIO_SAMPLE_RATE), "-b:a", MOBILE_AUDIO_BITRATE]
    else:
        args += ["-an"]
    args += ["-movflags", "+faststart"]
    return args


def normalize_mp4_for_mobile(
    source: Path, *, crf: int = DEFAULT_VIDEO_CRF, target_fps: int | None = None,
) -> bool:
    """Normalize an MP4 file in-place to the mobile-instant-play BT.709 contract.

    Returns True when transcoded, False when skipped (non-MP4 or already compliant).
    """
    source = Path(source)
    if source.suffix.lower() != ".mp4":
        return False
    try:
        if is_mobile_playback_compliant(source, target_fps=target_fps):
            return False
        spec = probe_video_streams(source)
    except FileNotFoundError as exc:
        if os.environ.get("DRAWING_ALLOW_FALLBACK_VIDEO_PREVIEW") == "1":
            return False
        raise RuntimeError("视频标准化导出需要 ffmpeg 与 ffprobe") from exc
    except (subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        raise RuntimeError(f"视频探针读取失败: {exc}") from exc

    effective_fps = float(target_fps) if target_fps is not None else spec.fps
    vf_chain = build_mobile_vf_chain(width=spec.width, height=spec.height, target_fps=target_fps)
    encode_args = build_mobile_encode_args(
        crf=crf, fps=effective_fps, width=spec.width, height=spec.height, has_audio=spec.has_audio,
    )
    tmp = source.with_name(f"{source.stem}.mobile.{uuid.uuid4().hex[:8]}.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source), "-vf", vf_chain, *encode_args, str(tmp)],
            capture_output=True, timeout=300, check=True,
        )
        verified = probe_video_streams(tmp)
        if verified.color_transfer != "bt709" or verified.codec_name != "h264":
            raise RuntimeError(
                f"标准化后校验失败: codec={verified.codec_name} color_transfer={verified.color_transfer}"
            )
        tmp.replace(source)
        return True
    except FileNotFoundError as exc:
        tmp.unlink(missing_ok=True)
        if os.environ.get("DRAWING_ALLOW_FALLBACK_VIDEO_PREVIEW") == "1":
            return False
        raise RuntimeError("视频标准化导出需要 ffmpeg 与 ffprobe") from exc
    except subprocess.SubprocessError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("视频未能完成移动端兼容封装") from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
