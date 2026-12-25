"""Media I/O for FaceCraft: probing, colour-correct decode/encode commands, frame grabs.

Everything that touches FFmpeg lives here so the preview and the final render share
exactly the same colour path (what you see in the preview is what gets exported).
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import tempfile
import uuid
from fractions import Fraction
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

STANDARD_RATES = [
    Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
    Fraction(50), Fraction(60000, 1001), Fraction(60), Fraction(120),
]
HDR_TRANSFERS = {"arib-std-b67": "hlg", "smpte2084": "pq"}
MP4_AUDIO = {"aac", "mp3", "alac", "ac3", "eac3"}


# ── Stills ───────────────────────────────────────────────────────────────

def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Read an image from any path. HEIC/HEIF (iPhone photos) go through macOS `sips`."""
    try:
        if os.path.splitext(path)[1].lower() in (".heic", ".heif"):
            tmp = os.path.join(tempfile.gettempdir(), f"facecraft_{uuid.uuid4().hex[:8]}.jpg")
            try:
                subprocess.run(
                    ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "95", path, "--out", tmp],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20,
                )
                data = np.fromfile(tmp, dtype=np.uint8)
            finally:
                if os.path.isfile(tmp):
                    os.remove(tmp)
        else:
            data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    try:
        ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


# ── Probing ──────────────────────────────────────────────────────────────

def _fraction(text: Optional[str]) -> Optional[Fraction]:
    try:
        value = Fraction(text or "0")
        return value if value > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _nominal_rate(avg: Optional[Fraction], raw: Optional[Fraction]) -> Tuple[Fraction, bool]:
    """Pick a constant frame rate for the clip. Returns (rate, is_variable)."""
    base = avg or raw or Fraction(30)
    nearest = min(STANDARD_RATES, key=lambda r: abs(float(r) - float(base)))
    if abs(float(nearest) - float(base)) / float(base) < 0.004:
        return nearest, False
    if raw and abs(float(raw) - float(base)) / float(base) < 0.004:
        return base.limit_denominator(1001), False  # constant but unusual (12, 15, 48 ...)
    # Variable frame rate (typical of phones and screen recordings): round up to a standard rate
    for rate in STANDARD_RATES:
        if float(rate) >= float(base) * 0.98:
            return rate, True
    return STANDARD_RATES[-1], True


def probe_video_info(video_path: str) -> Dict[str, object]:
    """Width/height are display dimensions (rotation applied) rounded down to even numbers."""
    info: Dict[str, object] = {
        "width": 0, "height": 0, "fps": 30.0, "duration": 0.0, "frames": 0,
        "rate": Fraction(30), "vfr": False, "hdr": None, "matrix": "bt709", "audio_codecs": [],
    }
    try:
        doc = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", video_path],
            timeout=25, stderr=subprocess.DEVNULL,
        ))
    except Exception:
        return info
    streams = doc.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        return info
    width, height = int(video.get("width", 0)), int(video.get("height", 0))
    rotation = 0.0
    for side in video.get("side_data_list", []):
        if "rotation" in side:
            rotation = float(side["rotation"])
    if int(round(abs(rotation) / 90.0)) % 2 == 1:
        width, height = height, width
    rate, vfr = _nominal_rate(_fraction(video.get("avg_frame_rate")), _fraction(video.get("r_frame_rate")))
    duration = 0.0
    for candidate in (video.get("duration"), doc.get("format", {}).get("duration")):
        try:
            duration = float(candidate)
            if duration > 0:
                break
        except (TypeError, ValueError):
            continue
    space = video.get("color_space", "unknown")
    if space in ("smpte170m", "bt470bg", "fcc"):
        matrix = "bt601"
    elif space in ("bt2020nc", "bt2020c"):
        matrix = "bt2020"
    elif space == "bt709":
        matrix = "bt709"
    else:  # untagged: same guess players make
        matrix = "bt709" if min(width, height) >= 720 else "bt601"
    info.update(
        width=width - width % 2, height=height - height % 2, fps=float(rate), rate=rate, vfr=vfr,
        duration=duration, frames=int(round(duration * float(rate))),
        hdr=HDR_TRANSFERS.get(video.get("color_transfer", "")), matrix=matrix,
        audio_codecs=[s.get("codec_name", "") for s in streams if s.get("codec_type") == "audio"],
    )
    return info


def output_rate(rate: Fraction, cap_30: bool) -> Fraction:
    """Halve/third high frame rates by a whole number so motion stays even (59.94 -> 29.97)."""
    if cap_30 and float(rate) > 31.0:
        return Fraction(rate) / math.ceil(float(rate) / 31.0)
    return Fraction(rate)


# ── HDR → SDR ────────────────────────────────────────────────────────────

def _hdr_to_sdr(signal: np.ndarray, kind: str) -> np.ndarray:
    """Map BT.2020 HLG/PQ signal values (…,3 RGB, 0-1) to BT.709 SDR signal values."""
    if kind == "hlg":
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        scene = np.where(signal <= 0.5, signal ** 2 / 3.0, (np.exp((signal - c) / a) + b) / 12.0)
        luma = scene @ np.array([0.2627, 0.6780, 0.0593])
        nits = 1000.0 * scene * np.maximum(luma, 1e-6)[..., None] ** 0.2
    else:
        m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
        p = np.maximum(signal, 0.0) ** (1.0 / m2)
        nits = 10000.0 * (np.maximum(p - c1, 0.0) / (c2 - c3 * p)) ** (1.0 / m1)
    linear = nits / 203.0  # 203 nits = HDR reference white
    # Leave everything below the knee untouched (skin lives there), roll highlights off above it
    knee, peak = 0.75, 1000.0 / 203.0
    top = np.max(linear, axis=-1, keepdims=True)
    x = np.clip((top - knee) / (peak - knee), 0.0, 1.0)
    slope = (peak - knee) / (1.0 - knee)
    rolled = knee + (1.0 - knee) * (slope * x / (1.0 + (slope - 1.0) * x))
    linear = linear * np.where(top > knee, rolled / np.maximum(top, 1e-6), 1.0)
    to709 = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
    return np.clip(linear @ to709.T, 0.0, 1.0) ** (1.0 / 2.2)


@lru_cache(maxsize=2)
def _hdr_lut_path(kind: str) -> str:
    """FFmpeg here has no zscale, so the conversion is baked into a 3D LUT."""
    size = 33
    axis = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")  # .cube: red varies fastest
    out = _hdr_to_sdr(np.stack([r, g, b], axis=-1).reshape(-1, 3), kind)
    path = os.path.join(tempfile.gettempdir(), f"facecraft_{kind}_{os.getpid()}.cube")
    with open(path, "w") as handle:
        handle.write(f"LUT_3D_SIZE {size}\n")
        np.savetxt(handle, out, fmt="%.6f")
    return path


# ── FFmpeg commands ──────────────────────────────────────────────────────

def _to_bgr_filters(info: Dict[str, object]) -> List[str]:
    chain = ["crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0"]
    if info.get("hdr"):
        chain += [f"scale=in_color_matrix={info['matrix']}:out_range=pc", "format=gbrp16le",
                  f"lut3d=file='{_hdr_lut_path(str(info['hdr']))}':interp=tetrahedral", "format=bgr24"]
    else:
        chain += [f"scale=in_color_matrix={info['matrix']}:out_range=pc", "format=bgr24"]
    return chain


def decode_command(path: str, info: Dict[str, object], rate: Fraction,
                   start: float = 0.0, duration: Optional[float] = None) -> List[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start > 0:
        cmd += ["-ss", f"{start:.4f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.4f}"]
    # `fps` always runs: it turns variable-rate phone clips into constant rate, keeping lip sync.
    chain = [f"fps={rate.numerator}/{rate.denominator}:start_time=0", *_to_bgr_filters(info)]
    return cmd + ["-i", path, "-map", "0:v:0", "-vf", ",".join(chain),
                  "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]


def grab_frame(path: str, info: Dict[str, object], sec: float) -> Optional[np.ndarray]:
    """One accurate frame at `sec`, through the same colour path as the render."""
    width, height = int(info["width"]), int(info["height"])
    if width <= 0 or height <= 0:
        return None
    last = max(0.0, float(info["duration"]) - 1.5 / max(float(info["fps"]), 1.0))
    for at in (min(max(0.0, sec), last), max(0.0, min(sec, last) - 0.5)):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{at:.4f}", "-i", path,
               "-map", "0:v:0", "-frames:v", "1", "-vf", ",".join(_to_bgr_filters(info)),
               "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        try:
            raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        if len(raw) >= width * height * 3:
            return np.frombuffer(raw[: width * height * 3], np.uint8).reshape(height, width, 3).copy()
    return None


@lru_cache(maxsize=1)
def videotoolbox_available() -> bool:
    if platform.system() != "Darwin":
        return False
    try:
        return subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i",
             "color=s=256x256:d=0.1", "-c:v", "h264_videotoolbox", "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def encode_command(output: str, width: int, height: int, rate: Fraction) -> List[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{width}x{height}", "-r", f"{rate.numerator}/{rate.denominator}", "-i", "pipe:0",
           # Convert with the BT.709 matrix *and* say so in the file, otherwise reds/skin shift.
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
    if videotoolbox_available():
        cmd += ["-c:v", "h264_videotoolbox", "-q:v", "72"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "17"]
    return cmd + ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                  "-color_range", "tv", "-movflags", "+faststart", output]


def mux_audio(video_only: str, source: str, output: str, info: Dict[str, object],
              start: float = 0.0, duration: Optional[float] = None) -> bool:
    """Put the source audio under the rendered picture. Copies the audio when it can."""
    trimmed = start > 0 or duration is not None
    first = (info.get("audio_codecs") or [""])[0]
    codec = ["-c:a", "copy"] if (first in MP4_AUDIO and not trimmed) else ["-c:a", "aac", "-b:a", "256k"]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", video_only]
    if start > 0:
        cmd += ["-ss", f"{start:.4f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.4f}"]
    cmd += ["-i", source, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *codec,
            "-movflags", "+faststart", output]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0 and os.path.isfile(output)
