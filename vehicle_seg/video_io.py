"""Video sizing, caching and reader/writer helpers.

The pure helpers (sizing, crop offset, cache key, overwrite guard) need only
the standard library. OpenCV and imageio-ffmpeg are imported lazily inside
the functions that use them, so importing this module never requires them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------

def _even(value: int) -> int:
    """Round down to an even dimension (H.264 requires even width/height)."""
    value = int(value)
    return max(2, value - (value % 2))


def output_size(src_w: int, src_h: int, width: int) -> tuple:
    """Output ``(width, height)`` for a source frame.

    ``width=0`` keeps the source resolution; otherwise the frame is scaled
    to that width with the aspect ratio preserved. Dimensions are always
    even so the result can be encoded as H.264.
    """
    src_w, src_h, width = int(src_w), int(src_h), int(width)
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"source dimensions must be positive, got {src_w}x{src_h}")
    if width < 0:
        raise ValueError(f"width must be >= 0, got {width}")
    if width == 0:
        return _even(src_w), _even(src_h)
    height = int(round(src_h * width / src_w))
    return _even(width), _even(height)


def road_top_offset(height: int, road_top: float) -> int:
    """Rows to exclude from the top of the frame before inference.

    ``road_top`` is a fraction of the frame height (0 = use the whole
    frame, 0.375 = ignore the top 37.5%, e.g. sky and buildings). The
    excluded band stays visible in the output; it is only skipped by the
    model, and overlays are shifted back down by this offset.
    """
    if not (0.0 <= float(road_top) < 1.0):
        raise ValueError(f"road_top must be in [0, 1), got {road_top}")
    if int(height) <= 0:
        raise ValueError(f"height must be positive, got {height}")
    return int(round(int(height) * float(road_top)))


def cache_key(source_path, options: dict) -> str:
    """Stable cache key for a rendered preview.

    Combines the source file's identity (absolute path, size, mtime) with
    the render options, so a repeat run with the same source and options
    reuses the cached render and any change produces a fresh one.
    """
    path = Path(source_path)
    stat = path.stat()  # raises FileNotFoundError if the source is gone
    payload = {
        "source": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "options": options,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return digest[:16]


def ensure_output_available(path) -> Path:
    """Return ``path`` if it is free to write; raise if it already exists.

    Existing outputs are never overwritten.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"output already exists and will not be overwritten: {path}"
        )
    return path


# --------------------------------------------------------------------------
# FFmpeg discovery and audio muxing
# --------------------------------------------------------------------------

def find_ffmpeg():
    """Path to an FFmpeg binary (via imageio-ffmpeg), or ``None``."""
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def mux_audio(video_path, source_path, output_path, ffmpeg=None) -> Path:
    """Write ``output_path`` as H.264 video + the source's audio as AAC.

    ``video_path`` is the rendered (silent) video; audio, when the source
    has any, is taken from ``source_path``. The output must not already
    exist. Raises ``RuntimeError`` if FFmpeg is unavailable or fails.
    """
    output_path = ensure_output_available(output_path)
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg not available (install imageio-ffmpeg) for H.264/AAC export"
        )
    cmd = [
        ffmpeg,
        "-n",  # never overwrite
        "-i", str(video_path),
        "-i", str(source_path),
        "-map", "0:v:0",
        "-map", "1:a:0?",  # optional: sources without audio still export
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError("FFmpeg export failed: " + " | ".join(tail))
    return output_path


# --------------------------------------------------------------------------
# Frame readers (common iterator interface)
# --------------------------------------------------------------------------

class OpenCVReader:
    """Iterate BGR frames from a video file using OpenCV."""

    def __init__(self, path):
        import cv2

        self._cv2 = cv2
        self.path = str(path)
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            self._cap.release()
            raise ValueError(f"could not decode video with OpenCV: {path}")
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0 else 30.0
        count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = count if count > 0 else None

    def __iter__(self):
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return
            yield frame

    def close(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FFmpegReader:
    """Iterate BGR frames by piping rawvideo out of FFmpeg.

    Used when OpenCV cannot decode the source, or when forced with
    ``--decoder ffmpeg``.
    """

    def __init__(self, path, ffmpeg=None):
        self.path = str(path)
        self.ffmpeg = ffmpeg or find_ffmpeg()
        if not self.ffmpeg:
            raise RuntimeError(
                "FFmpeg not available (install imageio-ffmpeg) for decoding"
            )
        self.width, self.height, self.fps = self._probe()
        self.frame_count = None
        self._proc = None

    def _probe(self):
        proc = subprocess.run(
            [self.ffmpeg, "-i", self.path],
            capture_output=True,
            text=True,
        )
        info = proc.stderr or ""
        match = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", info)
        if not match:
            raise ValueError(f"could not decode video with FFmpeg: {self.path}")
        width, height = int(match.group(1)), int(match.group(2))
        fps_match = re.search(r"([\d.]+)\s+fps", info)
        fps = float(fps_match.group(1)) if fps_match else 30.0
        return width, height, fps if fps > 0 else 30.0

    def __iter__(self):
        import numpy as np

        cmd = [
            self.ffmpeg,
            "-v", "error",
            "-i", self.path,
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        frame_bytes = self.width * self.height * 3
        try:
            while True:
                raw = self._proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    return
                yield np.frombuffer(raw, dtype=np.uint8).reshape(
                    (self.height, self.width, 3)
                ).copy()
        finally:
            self.close()

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.stdout:
                    self._proc.stdout.close()
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_reader(path, decoder: str = "auto"):
    """Open a frame reader for ``path``.

    ``decoder="auto"`` tries OpenCV first and falls back to FFmpeg;
    ``decoder="ffmpeg"`` forces the FFmpeg pipe.
    """
    if decoder == "ffmpeg":
        return FFmpegReader(path)
    if decoder != "auto":
        raise ValueError(f"unknown decoder: {decoder!r} (expected 'auto' or 'ffmpeg')")
    try:
        return OpenCVReader(path)
    except Exception:
        return FFmpegReader(path)


def open_writer(path, fps: float, size: tuple):
    """Open an OpenCV mp4v writer for ``size=(width, height)`` frames."""
    import cv2

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), tuple(size))
    if not writer.isOpened():
        writer.release()
        raise ValueError(f"could not open video writer for: {path}")
    return writer


def cache_path_for(source_path, options: dict, cache_dir=".cache") -> Path:
    """Where the rendered preview for this source+options lives."""
    stem = Path(source_path).stem or "video"
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem)
    return Path(cache_dir) / f"{safe_stem}-{cache_key(source_path, options)}.mp4"
