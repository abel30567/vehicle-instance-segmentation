# Vehicle Instance Segmentation

Turn passing traffic into pixels a computer can understand: segment and
track the cars, buses and trucks in your own traffic video, draw a
translucent coloured mask over each one, and label it with its tracking ID,
type and confidence — `#4 bus 59%`, `#3 car 90%`.

No training involved. It runs a pretrained YOLO11m segmentation model
(`yolo11m-seg.pt`, downloaded automatically on first run) through
[Ultralytics](https://docs.ultralytics.com/), with OpenCV for video IO and
drawing.

## Attribution

Inspired by Chris Oh's ([@chrisoh.zip](https://www.instagram.com/chrisoh.zip/))
"Computer Vision 101" reel (posted 2026-12-08):
<https://www.instagram.com/reel/Dgtn8dgKtfG/>

His own code is at
[chrisoh-zip/instance-segmentation](https://github.com/chrisoh-zip/instance-segmentation).
That repository has **no license**, so this project is an **independent
reimplementation of the functionality, written from scratch** — his code was
not copied. The short code excerpts that were visible on screen in the reel
are transcribed, with attribution, in
[`docs/from-the-video.md`](docs/from-the-video.md), and the same logic and
constants (mask blend, identity colours, tracking-ID fallback) are
implemented here. This repository is MIT licensed (see `LICENSE`).

## Install

Python 3.12 recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Preview a video (first run renders into `.cache/`, then plays back
smoothly; repeat runs with the same source and options reuse the cache):

```bash
python3 segmentation.py --source traffic.mp4
```

Press **Q** or **Esc**, or close the window, to exit the preview. Ctrl+C
stops rendering.

Export without a preview window (H.264 video, plus the source audio as AAC
when the source has audio; existing outputs are never overwritten):

```bash
python3 segmentation.py --source traffic.mp4 --headless --output exports/traffic-seg.mp4
```

Ignore the top of the frame during inference (sky, buildings, signs) while
keeping it visible in the output — here the top 37.5%:

```bash
python3 segmentation.py --source traffic.mp4 --road-top 0.375
```

Keep the source resolution instead of scaling to 1080 wide:

```bash
python3 segmentation.py --source traffic.mp4 --width 0
```

Use a GPU / Apple Silicon:

```bash
python3 segmentation.py --source traffic.mp4 --device 0    # CUDA GPU 0
python3 segmentation.py --source traffic.mp4 --device mps  # Apple Silicon
```

Just want to see the mask/label logic without installing anything heavy?
`demo.py` needs only NumPy and writes a synthetic segmented street frame:

```bash
python3 demo.py   # writes demo_frame.ppm
```

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--source` | *(required)* | Input video (local MP4/MOV). Never modified. |
| `--road-top` | `0` | Fraction of frame top excluded from inference but kept visible (e.g. `0.375`). |
| `--output` | — | Export path. Must not already exist. |
| `--headless` | off | Render/export only; no preview window. |
| `--clean` | off | Hide the title overlay. |
| `--width` | `1080` | Output width, aspect preserved. `0` = source resolution. |
| `--max-frames` | — | Process at most this many frames. |
| `--imgsz` | `640` | Model input size. Larger finds smaller vehicles, slower. |
| `--device` | `cpu` | `cpu`, `mps`, or a CUDA index such as `0`. |
| `--decoder` | `auto` | `auto` tries OpenCV, falls back to FFmpeg. `ffmpeg` forces FFmpeg. |
| `--model` | `yolo11m-seg.pt` | Weights file. Uses `models/yolo11m-seg.pt` if present, else auto-downloads. |
| `--conf` | `0.25` | Detection confidence threshold. |

## How it works

1. **Decode** the source with OpenCV (FFmpeg fallback for codecs OpenCV
   can't handle), scale to `--width`, and crop the `--road-top` band off
   for inference.
2. **Segment + track** each frame with YOLO11m-seg, restricted to the COCO
   vehicle classes car (2), bus (5) and truck (7), with persistent tracking
   so each vehicle keeps an ID across frames.
3. **Render** each instance mask as a translucent fill (58% frame + 42%
   identity colour), a 2px outline, and a label chip: `#<id> <type> <conf>%`.
   Detections the tracker hasn't ID'd yet show just type + confidence.
   Colours are chosen from the tracking ID (`COLORS[(id - 1) % 6]`), so a
   vehicle keeps its colour for as long as it keeps its ID.
4. **Cache / export / preview.** The render is cached in `.cache/` keyed by
   the source file and options. Exports are H.264 + AAC source audio via
   FFmpeg (from `imageio-ffmpeg`) at the source frame rate; without FFmpeg
   they fall back to a silent OpenCV mp4v file with a warning.

The pure logic (palette, labels, blending, sizing, cache keys) lives in
`vehicle_seg/` and is unit-tested with NumPy only:

```bash
python3 -m unittest discover -s tests -v
```

## Limitations

- Small, distant or obscured vehicles can be missed; lower `--conf` or raise
  `--imgsz` to trade speed for recall.
- Tracking IDs can change or swap, especially under occlusion — an ID is a
  best-effort track, not a permanent vehicle identity.
- The colour palette has six entries and repeats, so two vehicles can share
  a colour. Colour ≠ unique ID.
- This is a visualization demo, not a counting or traffic-safety system.
- License plates and faces are **not** blurred. Check your local rules
  before publishing footage of other people's vehicles.

## Sources

- Reel: <https://www.instagram.com/reel/Dgtn8dgKtfG/> — Chris Oh
  (@chrisoh.zip), "Computer Vision 101", 2026-12-08.
- Creator's repo: <https://github.com/chrisoh-zip/instance-segmentation>
  (public, no license — see Attribution above).
- Code visible in the reel: [`docs/from-the-video.md`](docs/from-the-video.md).
- Evidence and verification notes: [`research.md`](research.md).
- Ultralytics YOLO11: <https://docs.ultralytics.com/models/yolo11/>
