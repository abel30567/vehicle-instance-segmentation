# Code from the video

Short excerpts transcribed by frame-stepping Chris Oh's "Computer Vision
101" reel (<https://www.instagram.com/reel/Dgtn8dgKtfG/>, @chrisoh.zip,
posted 2026-12-08, 39 seconds). Timestamps are approximate. `[cut off]`
marks code that ran off the edge of the editor in the reel — it is **not**
guessed or completed here. Only the short excerpts below were visible;
everything else in this repository was written independently (see the
attribution note in the README).

The reel builds the program in stages, each shown as a titled editor tab
next to the running result.

## ~0:11–0:13 — "01 / Original video"

Skeleton that just plays the source:

```python
import cv2

WINDOW = "Webcam"

def run():
    camera = cv2.VideoCapture(0)
    ...

if __name__ == "__main__":
    raise SystemExit(run())
```

(The main guard's exact form was partially visible; `raise SystemExit(run())`
is the readable reading. The ellipsis marks lines that were not readable.)

## ~0:14–0:18 — "02 / Bounding boxes"

First overlay version: per-class coloured rectangles.

```python
def render(frame, result, y_offset):
    out = frame.copy()
    if result is None:
        return out
    boxes = result.boxes
    for i, box in enumerate(boxes):
        color = CLASS_COLORS.get(int(box.cls.item()), COLORS[0])
        x1, y1, x2, y2 = np.rint(box.xyxy[0].cpu().numpy()).astype(int)
        y1 += y_offset
        y2 += y_offset
        cv2.rectangle(...)  # arguments never readable
```

## ~0:19–0:24 — Mask version (white silhouettes on black)

```python
out = np.zeros_like(frame)
polygons = result.masks.xy if result.masks is not None else []
...
poly = np.rint(polygons[i] + [0, y_offset]).astype(np.int32)
if len(poly) < 3:
    continue
mask = np.zeros(frame.shape[:2], np.uint8)
cv2.fillPoly(mask, [poly], 255)
selected = mask > 0
out[selected] = ...  # being typed when the stage changed
```

## ~0:25–0:29 — Coloured translucent masks

Identity starts as the detection's position; the blend and outline appear:

```python
identity = i + 1
color = COLORS[(identity - 1) % len(COLORS)]
out[selected] = (out[selected] * 0.58 + np.array(color) * 0.42).astype(np.uin[cut off]
cv2.polylines(out, [poly], True, color, 2, cv2.LINE_AA)
```

The palette definition was only partially on screen:

```python
COLORS = [(255, 190, 40), (70, 235, 100), (190, [cut off]
```

So the first two colours are known exactly — `(255, 190, 40)` and
`(70, 235, 100)`, in OpenCV BGR order — and a third begins with `190`. The
rest of the palette was never readable. This repo keeps the first two
entries verbatim and chooses the remaining four itself
(`vehicle_seg/render.py`).

## ~0:30–0:36 — Tracking

The identity line changes so colour follows the tracker instead of the
detection order:

```python
identity = int(box.id.item()) if box.id is not None else i + 1
```

That one line is the whole trick behind stable colours: same tracking ID →
same palette slot → same colour, frame after frame. Detections without a
tracking ID fall back to their position in the frame.

## Not shown in the video

The reel never shows, so this repo chooses for itself:

- model loading, the weights filename, or the inference/track call;
- the confidence threshold (we use `--conf 0.25`);
- imports beyond `cv2`;
- the label-drawing code (the `#4 bus 59%` chips are visible in the result,
  but the code that draws them is not);
- the full colour palette or the `CLASS_COLORS` definition;
- the title-overlay text.

The caption points to the creator's full code at
[chrisoh-zip/instance-segmentation](https://github.com/chrisoh-zip/instance-segmentation).
That repo has no license, so it was not copied; this implementation was
written from scratch around the excerpts above and the behaviour visible in
the reel.
