# Research notes

Evidence behind this repo, what was verified, and what still needs a real
run. Checked 2026-12-12.

## The reel

- Creator: Chris Oh, [@chrisoh.zip](https://www.instagram.com/chrisoh.zip/).
- Reel: <https://www.instagram.com/reel/Dgtn8dgKtfG/>, posted 2026-12-08,
  39 seconds, titled "Computer Vision 101".
- Caption, in summary: turning passing traffic into pixels a computer can
  understand, with the full code on his GitHub
  (`chrisoh-zip/instance-segmentation`).
- What it shows: a traffic video where each car, bus and truck gets a
  translucent coloured mask, an outline, and a label with tracking ID, type
  and confidence (the thumbnail shows labels like `#4 bus 59%` and
  `#3 car 90%`). The code is built up in stages on screen — original video,
  bounding boxes, masks, coloured masks, then tracking — transcribed in
  [`docs/from-the-video.md`](docs/from-the-video.md).

## The creator's repo

- `chrisoh-zip/instance-segmentation` is public, created 2026-12-09,
  containing a single `segmentation.py`, a README and a requirements file.
- **It has no license.** That is why this repo is an independent
  reimplementation written from scratch: the creator's code was not fetched
  or copied. Only facts from his README (flag names, defaults, behaviour,
  requirements) and the short on-screen excerpts from the reel were used,
  with attribution in the README.
- Spec facts taken from his README: `--source` (required, local MP4/MOV),
  `--road-top` (default 0, example 0.375), `--output`, `--headless`,
  `--clean`, `--width` (default 1080, 0 = source resolution), `--max-frames`,
  `--imgsz`, `--device` (default cpu; `mps` / `0` for CUDA),
  `--decoder ffmpeg`, `--model` (default `yolo11m-seg.pt`, or
  `models/yolo11m-seg.pt` if present). First run renders into `.cache/`
  before smooth preview; repeat runs reuse the cache. Export is H.264 +
  AAC source audio at source fps. Existing outputs are never overwritten;
  the input is not modified. Requirements: `ultralytics>=8.3,<9`,
  `opencv-python>=4.10,<6`, `numpy>=1.26,<3`, `imageio-ffmpeg>=0.6,<1`,
  `lap>=0.5`; Python 3.12 recommended.

## Code visible in the video

Frame-stepping the reel recovered the render logic and constants (full
transcription in `docs/from-the-video.md`):

- `render(frame, result, y_offset)` with a `None`-result early return;
- mask polygons from `result.masks.xy`, shifted by `[0, y_offset]`,
  polygons with fewer than 3 points skipped;
- `cv2.fillPoly` into a single-channel mask, `selected = mask > 0`;
- identity colour `COLORS[(identity - 1) % len(COLORS)]`;
- translucent blend `out[selected] * 0.58 + color * 0.42`;
- outline `cv2.polylines(out, [poly], True, color, 2, cv2.LINE_AA)`;
- tracking identity `int(box.id.item()) if box.id is not None else i + 1`;
- first two palette colours exactly: `(255, 190, 40)`, `(70, 235, 100)`
  (BGR); a third starts with `190` and runs off screen.

Not shown: model loading, weights filename, inference/track call,
confidence threshold, imports beyond `cv2`, label-drawing code, full
palette, `CLASS_COLORS` definition, title text. Our choices for these are
documented in the README/code (`--conf 0.25`, label chips, title
"Vehicle instance segmentation", four additional palette colours).

## Verification checklist

Verified locally in the build environment (Python 3.12.3, NumPy 1.26.4;
OpenCV and Ultralytics **not** installed there — by design the core logic
and `--help` work without them):

- [x] Unit tests pass (`python3 -m unittest discover -s tests -v`):
  palette (6 colours, first two match the video), colour modulo wrap,
  identity fallback, label formatting/rounding, exact 0.58/0.42 blend,
  output sizing (default/native/aspect/even), road-top offset + validation,
  cache-key stability, overwrite guard, class mapping, CLI defaults,
  `--source` required, `--help` exits 0 without cv2/ultralytics, demo
  writes a valid PPM.
- [x] `python3 demo.py` runs offline and writes `demo_frame.ppm`.
- [x] `python3 segmentation.py --help` works without cv2/ultralytics.

Not verified here — needs a real run with weights and footage:

- [ ] End-to-end render on a real traffic video (model download of
  `yolo11m-seg.pt`, tracking quality, label placement on real masks).
- [ ] Preview window behaviour (Q/Esc/close) on a desktop OS.
- [ ] H.264/AAC export muxing against a source that has audio.
- [ ] `--device mps` / CUDA paths and `--decoder ffmpeg` on a codec OpenCV
  can't decode.
- [ ] Cache reuse across repeat runs with real footage.

## Open items

- Full six-colour palette: only the first two entries (and the start of the
  third) were readable in the reel. Entries 3–6 here are our choices; if the
  creator publishes a license or the full palette, they can be aligned.
- Label-chip drawing and title text are our design; the reel shows the
  labels but not the code.
- Confidence threshold was not shown; `--conf 0.25` is the Ultralytics
  default and is exposed as a flag.
