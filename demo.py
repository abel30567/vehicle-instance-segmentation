#!/usr/bin/env python3
"""Offline demo: the mask-blend and label logic on a synthetic street frame.

Needs only NumPy — no OpenCV, no Ultralytics, no model weights, no video.
Builds a fake traffic scene, tints three vehicle masks with their identity
colours using the same 0.58/0.42 blend as the real renderer, and writes the
result to ``demo_frame.ppm`` (binary P6) so you can open it in any image
viewer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vehicle_seg.render import (
    blend_mask,
    color_for_identity,
    format_label,
    identity_for,
)

WIDTH, HEIGHT = 640, 360
OUTPUT = Path("demo_frame.ppm")


def synthetic_frame() -> np.ndarray:
    """A simple BGR street scene: sky gradient, road, lane markings."""
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    horizon = HEIGHT // 2
    # Sky: vertical gradient.
    for y in range(horizon):
        shade = int(200 - 90 * y / max(1, horizon))
        frame[y, :, :] = (shade, shade - 30, shade - 70)  # BGR pale blue
    # Road: dark asphalt with a lighter shoulder line.
    frame[horizon:, :, :] = (55, 55, 55)
    frame[horizon:horizon + 4, :, :] = (180, 180, 180)
    # Dashed centre line.
    lane_y = horizon + (HEIGHT - horizon) // 2
    for x in range(10, WIDTH, 70):
        frame[lane_y:lane_y + 5, x:x + 38] = (240, 240, 240)
    return frame


# (track id or None, COCO class id, confidence, x, y, w, h, body BGR)
# The truck has no tracking ID yet, so it falls back to its 1-based position
# in the list for its colour, exactly like the real renderer.
VEHICLES = [
    (None, 7, 0.77, 505, 225, 115, 80, (100, 110, 90)),  # truck, no track id
    (3, 2, 0.90, 60, 215, 150, 70, (90, 90, 160)),     # car
    (4, 5, 0.59, 260, 185, 220, 110, (120, 140, 120)),  # bus
]


def build_demo() -> tuple:
    """Return (frame, labels) with identity-coloured masks blended in."""
    frame = synthetic_frame()
    labels = []
    for index, (track_id, class_id, conf, x, y, w, h, body) in enumerate(VEHICLES):
        # Vehicle body, then a slightly inset mask standing in for the
        # model's instance polygon.
        frame[y:y + h, x:x + w] = body
        frame[y + 8:y + 28, x + 12:x + w - 12] = (40, 40, 40)  # windows
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        mask[y:y + h, x:x + w] = True
        identity = identity_for(track_id, index)
        color = color_for_identity(identity)
        frame = blend_mask(frame, mask, color)
        # Outline in the full-strength identity colour.
        frame[y:y + 2, x:x + w] = color
        frame[y + h - 2:y + h, x:x + w] = color
        frame[y:y + h, x:x + 2] = color
        frame[y:y + h, x + w - 2:x + w] = color
        label = format_label(track_id if track_id is not None else None,
                             class_id, conf)
        labels.append((label, color))
    return frame, labels


def write_ppm(frame_bgr: np.ndarray, path: Path) -> None:
    """Write a BGR frame as a binary PPM (P6, RGB)."""
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    header = f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode("ascii")
    path.write_bytes(header + rgb.tobytes())


def main() -> int:
    frame, labels = build_demo()
    write_ppm(frame, OUTPUT)
    print("Synthetic street frame with three segmented vehicles:")
    for label, color in labels:
        print(f"  {label:<12} identity colour (BGR) {color}")
    print(f"Wrote {OUTPUT} ({WIDTH}x{HEIGHT} PPM).")
    print("Masks use the reel's blend: 58% frame + 42% identity colour.")
    print("For real video: python3 segmentation.py --source traffic.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
