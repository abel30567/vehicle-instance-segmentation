"""Vehicle instance segmentation: masks, tracking IDs and labels for traffic video."""

from .render import (
    CLASS_COLORS,
    CLASS_NAMES,
    COLORS,
    VEHICLE_CLASSES,
    blend_mask,
    color_for_identity,
    format_label,
    identity_for,
    render,
)
from .video_io import (
    cache_key,
    cache_path_for,
    ensure_output_available,
    find_ffmpeg,
    mux_audio,
    open_reader,
    open_writer,
    output_size,
    road_top_offset,
)

__all__ = [
    "CLASS_COLORS",
    "CLASS_NAMES",
    "COLORS",
    "VEHICLE_CLASSES",
    "blend_mask",
    "cache_key",
    "cache_path_for",
    "color_for_identity",
    "ensure_output_available",
    "find_ffmpeg",
    "format_label",
    "identity_for",
    "mux_audio",
    "open_reader",
    "open_writer",
    "output_size",
    "render",
    "road_top_offset",
]
