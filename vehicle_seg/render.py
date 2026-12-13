"""Rendering helpers: identity colours, labels, mask blending, overlay drawing.

The core logic (palette, identity, labels, blending) is pure NumPy so it can
be unit-tested without OpenCV installed. Only :func:`render` needs OpenCV,
and it imports it lazily.

Colour convention: OpenCV frames are BGR, so every colour here is a BGR
triple. The first two palette entries are exactly the values that were
readable in the source reel (see ``docs/from-the-video.md``); the remaining
four are our own choices, picked to be vivid and mutually distinct. The
palette has six entries and repeats, so a colour is a visual aid, not a
globally unique vehicle ID.
"""

from __future__ import annotations

import numpy as np

# BGR palette. Entries 1-2 were readable in the reel; 3-6 are ours.
COLORS = [
    (255, 190, 40),   # light blue  (from the video)
    (70, 235, 100),   # green       (from the video)
    (60, 60, 245),    # red         (our choice)
    (240, 100, 240),  # magenta     (our choice)
    (40, 200, 255),   # orange      (our choice)
    (230, 230, 60),   # cyan        (our choice)
]

# COCO class ids the model is restricted to.
CLASS_NAMES = {
    2: "car",
    5: "bus",
    7: "truck",
}

# Fallback per-class colours (used by the bounding-box stage in the reel;
# the mask stage colours by tracking identity instead).
CLASS_COLORS = {
    2: COLORS[0],
    5: COLORS[1],
    7: COLORS[4],
}

VEHICLE_CLASSES = sorted(CLASS_NAMES)  # [2, 5, 7]

# Mask blend weights, as typed in the reel: keep 58% of the frame pixel and
# mix in 42% of the identity colour, giving a translucent mask.
FRAME_WEIGHT = 0.58
COLOR_WEIGHT = 0.42

TITLE = "Vehicle instance segmentation"


def color_for_identity(identity: int) -> tuple:
    """Colour for a 1-based tracking identity; the palette repeats."""
    return COLORS[(int(identity) - 1) % len(COLORS)]


def _scalar(value):
    """Best-effort conversion of a tensor/array/scalar to a Python scalar."""
    if value is None:
        return None
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (ValueError, RuntimeError):
            pass
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return None
        return _scalar(value[0])
    return value


def identity_for(box_id, index: int) -> int:
    """Tracking identity for a detection.

    Mirrors the reel's tracking stage: use the tracker's ID when there is
    one, otherwise fall back to the detection's 1-based position in the
    frame. ``box_id`` may be ``None``, a number, or a tensor-like object.
    """
    value = _scalar(box_id)
    if value is not None:
        return int(value)
    return int(index) + 1


def has_tracking_id(box_id) -> bool:
    """True when the detection carries a real tracker ID."""
    return _scalar(box_id) is not None


def format_label(identity, class_id: int, confidence: float) -> str:
    """Label text, e.g. ``"#4 bus 59%"`` or, without a track ID, ``"bus 59%"``."""
    name = CLASS_NAMES.get(int(class_id), f"class {int(class_id)}")
    percent = int(round(float(confidence) * 100))
    if identity is None:
        return f"{name} {percent}%"
    return f"#{int(identity)} {name} {percent}%"


def blend_mask(frame: np.ndarray, selected: np.ndarray, color) -> np.ndarray:
    """Return a copy of ``frame`` with ``selected`` pixels tinted by ``color``.

    Implements the reel's blend exactly:
    ``out[selected] = frame[selected] * 0.58 + color * 0.42``.
    Pixels outside ``selected`` are untouched and the input is not modified.
    """
    out = frame.copy()
    if selected is None or not np.any(selected):
        return out
    blended = (
        out[selected].astype(np.float64) * FRAME_WEIGHT
        + np.array(color, dtype=np.float64) * COLOR_WEIGHT
    )
    out[selected] = blended.astype(np.uint8)
    return out


def _box_xyxy(box):
    xyxy = getattr(box, "xyxy", None)
    if xyxy is None:
        return None
    arr = xyxy
    cpu = getattr(arr, "cpu", None)
    if callable(cpu):
        arr = cpu()
    numpy_fn = getattr(arr, "numpy", None)
    if callable(numpy_fn):
        arr = numpy_fn()
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if arr.size < 4:
        return None
    return np.rint(arr[:4]).astype(int)


def _draw_label(cv2, out, text, x, y, color):
    """Draw a filled label chip with ``text`` at (x, y) = top-left of the box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 4
    chip_w, chip_h = text_w + pad * 2, text_h + baseline + pad * 2
    x0 = max(0, min(int(x), max(0, out.shape[1] - chip_w)))
    y0 = int(y) - chip_h
    if y0 < 0:
        y0 = max(0, int(y))
    cv2.rectangle(out, (x0, y0), (x0 + chip_w, y0 + chip_h), color, -1)
    cv2.putText(
        out,
        text,
        (x0 + pad, y0 + pad + text_h),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def render(frame, result, y_offset: int = 0, clean: bool = False):
    """Draw translucent instance masks, outlines and labels onto ``frame``.

    ``result`` is one Ultralytics result (``result.boxes`` / ``result.masks``)
    from inference on the frame cropped by ``y_offset`` rows at the top; the
    offset is added back so overlays land in full-frame coordinates. A
    ``None`` result returns an untouched copy. With ``clean=True`` the title
    overlay is omitted. Requires OpenCV (imported lazily).
    """
    import cv2

    out = frame.copy()
    if result is not None:
        boxes = getattr(result, "boxes", None) or []
        masks = getattr(result, "masks", None)
        polygons = list(masks.xy) if masks is not None and masks.xy is not None else []

        for i, box in enumerate(boxes):
            box_id = getattr(box, "id", None)
            identity = identity_for(box_id, i)
            color = color_for_identity(identity)
            class_id = int(_scalar(getattr(box, "cls", 0)) or 0)
            confidence = float(_scalar(getattr(box, "conf", 0.0)) or 0.0)
            label = format_label(
                identity if has_tracking_id(box_id) else None,
                class_id,
                confidence,
            )
            xyxy = _box_xyxy(box)

            if i < len(polygons):
                poly = np.rint(
                    np.asarray(polygons[i], dtype=np.float64) + [0, y_offset]
                ).astype(np.int32)
                if len(poly) < 3:
                    continue
                mask = np.zeros(frame.shape[:2], np.uint8)
                cv2.fillPoly(mask, [poly], 255)
                selected = mask > 0
                out = blend_mask(out, selected, color)
                cv2.polylines(out, [poly], True, color, 2, cv2.LINE_AA)
                label_x, label_y = int(poly[:, 0].min()), int(poly[:, 1].min())
            elif xyxy is not None:
                # No mask for this detection: still label it at the box corner.
                label_x, label_y = int(xyxy[0]), int(xyxy[1]) + int(y_offset)
            else:
                continue

            _draw_label(cv2, out, label, label_x, label_y, color)

    if not clean:
        cv2.putText(
            out,
            TITLE,
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            TITLE,
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out
