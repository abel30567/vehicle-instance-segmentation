#!/usr/bin/env python3
"""Segment and track cars, buses and trucks in your own traffic video.

Uses a pretrained YOLO11m segmentation model (no training) via Ultralytics,
draws a translucent coloured mask + outline per vehicle, and labels each one
with its tracking ID, type and confidence, e.g. ``#4 bus 59%``. Colours come
from the tracking ID, so a vehicle keeps its colour across frames (the
six-colour palette repeats, so colours are not unique IDs).

The first run renders a processed video into ``.cache/`` and then plays it
back smoothly; a repeat run with the same source and options reuses the
cache. ``--headless`` skips the preview window and just renders/exports.
Existing outputs are never overwritten and the input file is never modified.

Inspired by Chris Oh's "Computer Vision 101" reel; written independently.
See README.md for attribution and docs/from-the-video.md for the code that
was visible in the reel.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from vehicle_seg.render import VEHICLE_CLASSES, render
from vehicle_seg.video_io import (
    cache_path_for,
    ensure_output_available,
    mux_audio,
    open_reader,
    open_writer,
    output_size,
    road_top_offset,
)

WINDOW = "Vehicle Instance Segmentation"
DEFAULT_MODEL = "yolo11m-seg.pt"
LOCAL_MODEL = Path("models") / DEFAULT_MODEL


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segmentation.py",
        description=(
            "Segment and track cars, buses and trucks in a traffic video "
            "with a pretrained YOLO11m segmentation model."
        ),
    )
    parser.add_argument(
        "--source",
        required=True,
        help="input video file (local MP4/MOV); never modified",
    )
    parser.add_argument(
        "--road-top",
        type=float,
        default=0.0,
        help=(
            "fraction of the frame top excluded from inference but kept "
            "visible, e.g. 0.375 ignores the top 37.5%% (default: 0)"
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="export path for the rendered video (must not already exist)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="render/export only; do not open the preview window",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="hide the title overlay",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1080,
        help="output width in pixels, aspect preserved; 0 = source resolution (default: 1080)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="process at most this many frames",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="model input size (default: 640)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="inference device: cpu, mps, or a CUDA index such as 0 (default: cpu)",
    )
    parser.add_argument(
        "--decoder",
        choices=["auto", "ffmpeg"],
        default="auto",
        help="video decoder: auto tries OpenCV then FFmpeg; ffmpeg forces FFmpeg",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "model weights (default: models/yolo11m-seg.pt if present, "
            "otherwise yolo11m-seg.pt, auto-downloaded on first run)"
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="detection confidence threshold (default: 0.25)",
    )
    return parser


def resolve_model_path(model_arg, base_dir=".") -> str:
    """Weights to load: explicit ``--model``, else a local copy, else the name
    Ultralytics will auto-download on first run."""
    if model_arg:
        return str(model_arg)
    local = Path(base_dir) / LOCAL_MODEL
    if local.is_file():
        return str(local)
    return DEFAULT_MODEL


def _validate(args) -> str | None:
    """Return an error message, or None if the arguments are usable."""
    if not Path(args.source).is_file():
        return f"source video not found: {args.source}"
    if not (0.0 <= args.road_top < 1.0):
        return f"--road-top must be in [0, 1), got {args.road_top}"
    if args.width < 0:
        return f"--width must be >= 0, got {args.width}"
    if args.max_frames is not None and args.max_frames <= 0:
        return f"--max-frames must be positive, got {args.max_frames}"
    if args.imgsz <= 0:
        return f"--imgsz must be positive, got {args.imgsz}"
    if not (0.0 < args.conf <= 1.0):
        return f"--conf must be in (0, 1], got {args.conf}"
    if args.output:
        try:
            ensure_output_available(args.output)
        except FileExistsError as exc:
            return str(exc)
    return None


def _load_model(model_path: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed; run: pip install -r requirements.txt"
        ) from exc
    return YOLO(model_path)


def render_video(source: str, dest: Path, args, model) -> int:
    """Render the segmented video to ``dest`` (silent mp4v). Returns frames."""
    import cv2

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial.mp4")
    frames_done = 0
    with open_reader(source, decoder=args.decoder) as reader:
        out_w, out_h = output_size(reader.width, reader.height, args.width)
        y_offset = road_top_offset(out_h, args.road_top)
        writer = open_writer(tmp, reader.fps, (out_w, out_h))
        try:
            for frame in reader:
                if args.max_frames is not None and frames_done >= args.max_frames:
                    break
                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h))
                inference = frame[y_offset:] if y_offset else frame
                results = model.track(
                    inference,
                    persist=True,
                    classes=VEHICLE_CLASSES,
                    imgsz=args.imgsz,
                    device=args.device,
                    conf=args.conf,
                    verbose=False,
                )
                result = results[0] if results else None
                writer.write(render(frame, result, y_offset, clean=args.clean))
                frames_done += 1
                if frames_done % 30 == 0:
                    if reader.frame_count:
                        pct = min(100.0, 100.0 * frames_done / reader.frame_count)
                        print(f"\rrendering... {frames_done} frames ({pct:.0f}%)",
                              end="", flush=True)
                    else:
                        print(f"\rrendering... {frames_done} frames",
                              end="", flush=True)
        finally:
            writer.release()
    if frames_done == 0:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"no frames could be decoded from: {source}")
    print(f"\rrendered {frames_done} frames -> {dest}        ")
    tmp.replace(dest)
    return frames_done


def export_video(rendered: Path, source: str, output: str) -> Path:
    """Export H.264 + source audio (AAC) when FFmpeg is available.

    Falls back to copying the OpenCV mp4v render (silent) with a warning.
    Never overwrites an existing output.
    """
    ensure_output_available(output)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    try:
        return mux_audio(rendered, source, output)
    except (RuntimeError, FileExistsError) as exc:
        if isinstance(exc, FileExistsError):
            raise
        print(f"warning: {exc}; exporting silent mp4v instead", file=sys.stderr)
        ensure_output_available(output)
        shutil.copyfile(rendered, output)
        return Path(output)


def preview(path: Path) -> None:
    """Play the rendered video at its frame rate; Q / Esc / close quits."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"could not open rendered video for preview: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = max(1, int(round(1000 / fps))) if fps and fps > 0 else 33
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or Esc
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run(args) -> int:
    error = _validate(args)
    if error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    model_path = resolve_model_path(args.model)
    options = {
        "road_top": args.road_top,
        "width": args.width,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "clean": args.clean,
        "max_frames": args.max_frames,
        "model": model_path,
    }
    cached = cache_path_for(args.source, options)

    if cached.is_file():
        print(f"using cached render: {cached}")
    else:
        print(f"rendering {args.source} (model: {model_path}, device: {args.device})")
        model = _load_model(model_path)
        render_video(args.source, cached, args, model)

    if args.output:
        exported = export_video(cached, args.source, args.output)
        print(f"exported: {exported}")

    if args.headless:
        if not args.output:
            print(f"rendered video: {cached}")
        return 0

    print("preview: press Q or Esc, or close the window, to exit")
    preview(cached)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
