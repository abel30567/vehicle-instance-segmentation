"""Unit tests for the pure-NumPy core. No OpenCV/Ultralytics required."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vehicle_seg.render import (  # noqa: E402
    CLASS_NAMES,
    COLORS,
    blend_mask,
    color_for_identity,
    format_label,
    identity_for,
)
from vehicle_seg.video_io import (  # noqa: E402
    cache_key,
    ensure_output_available,
    output_size,
    road_top_offset,
)
import segmentation  # noqa: E402


class TestPalette(unittest.TestCase):
    def test_six_colors_first_two_match_video(self):
        self.assertEqual(len(COLORS), 6)
        self.assertEqual(COLORS[0], (255, 190, 40))
        self.assertEqual(COLORS[1], (70, 235, 100))

    def test_color_modulo_wraps(self):
        self.assertEqual(color_for_identity(1), COLORS[0])
        self.assertEqual(color_for_identity(6), COLORS[5])
        self.assertEqual(color_for_identity(7), COLORS[0])
        self.assertEqual(color_for_identity(13), COLORS[0])

    def test_class_mapping(self):
        self.assertEqual(CLASS_NAMES, {2: "car", 5: "bus", 7: "truck"})


class TestIdentityAndLabels(unittest.TestCase):
    def test_identity_uses_track_id(self):
        self.assertEqual(identity_for(4, 0), 4)
        self.assertEqual(identity_for(9, 2), 9)

    def test_identity_falls_back_to_index_plus_one(self):
        self.assertEqual(identity_for(None, 0), 1)
        self.assertEqual(identity_for(None, 2), 3)

    def test_label_with_id(self):
        self.assertEqual(format_label(4, 5, 0.59), "#4 bus 59%")
        self.assertEqual(format_label(3, 2, 0.90), "#3 car 90%")

    def test_label_without_id(self):
        self.assertEqual(format_label(None, 7, 0.77), "truck 77%")

    def test_label_percent_rounding(self):
        self.assertEqual(format_label(1, 2, 0.594), "#1 car 59%")
        self.assertEqual(format_label(1, 2, 0.596), "#1 car 60%")
        self.assertEqual(format_label(1, 2, 1.0), "#1 car 100%")


class TestBlend(unittest.TestCase):
    def test_blend_math_exact(self):
        frame = np.full((2, 2, 3), 100, dtype=np.uint8)
        selected = np.array([[True, False], [False, False]])
        out = blend_mask(frame, selected, (255, 190, 40))
        expected = (100 * 0.58 + np.array([255, 190, 40]) * 0.42).astype(np.uint8)
        np.testing.assert_array_equal(out[0, 0], expected)

    def test_blend_leaves_unselected_and_input_untouched(self):
        frame = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        original = frame.copy()
        selected = np.array([[True, False], [False, True]])
        out = blend_mask(frame, selected, (0, 0, 0))
        np.testing.assert_array_equal(frame, original)
        np.testing.assert_array_equal(out[0, 1], original[0, 1])
        np.testing.assert_array_equal(out[1, 0], original[1, 0])


class TestSizing(unittest.TestCase):
    def test_output_size_default_width(self):
        self.assertEqual(output_size(1920, 1080, 1080), (1080, 608))

    def test_output_size_native(self):
        self.assertEqual(output_size(1920, 1080, 0), (1920, 1080))

    def test_output_size_aspect_and_even(self):
        w, h = output_size(1280, 720, 641)
        self.assertEqual(w % 2, 0)
        self.assertEqual(h % 2, 0)
        self.assertAlmostEqual(w / h, 1280 / 720, delta=0.02)

    def test_output_size_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            output_size(0, 1080, 1080)
        with self.assertRaises(ValueError):
            output_size(1920, 1080, -1)


class TestRoadTop(unittest.TestCase):
    def test_offset_math(self):
        self.assertEqual(road_top_offset(1080, 0.0), 0)
        self.assertEqual(road_top_offset(1080, 0.375), 405)
        self.assertEqual(road_top_offset(720, 0.5), 360)

    def test_invalid_values_raise(self):
        for bad in (-0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                road_top_offset(1080, bad)


class TestCacheAndOutputGuard(unittest.TestCase):
    def test_cache_key_stable_and_option_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "traffic.mp4"
            src.write_bytes(b"fake video bytes")
            opts = {"width": 1080, "road_top": 0.0}
            key1 = cache_key(src, opts)
            self.assertEqual(key1, cache_key(src, dict(opts)))
            self.assertNotEqual(key1, cache_key(src, {"width": 720, "road_top": 0.0}))

    def test_ensure_output_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            free = Path(tmp) / "out.mp4"
            self.assertEqual(ensure_output_available(free), free)
            free.write_bytes(b"x")
            with self.assertRaises(FileExistsError):
                ensure_output_available(free)


class TestCli(unittest.TestCase):
    def test_parser_defaults(self):
        args = segmentation.build_parser().parse_args(["--source", "traffic.mp4"])
        self.assertEqual(args.width, 1080)
        self.assertEqual(args.road_top, 0.0)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.imgsz, 640)
        self.assertEqual(args.conf, 0.25)
        self.assertEqual(args.decoder, "auto")
        self.assertFalse(args.headless)
        self.assertFalse(args.clean)
        self.assertIsNone(args.output)
        self.assertIsNone(args.max_frames)
        self.assertIsNone(args.model)

    def test_source_required(self):
        with self.assertRaises(SystemExit):
            segmentation.build_parser().parse_args([])

    def test_model_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                segmentation.resolve_model_path(None, tmp), "yolo11m-seg.pt"
            )
            models = Path(tmp) / "models"
            models.mkdir()
            (models / "yolo11m-seg.pt").write_bytes(b"weights")
            self.assertEqual(
                segmentation.resolve_model_path(None, tmp),
                str(models / "yolo11m-seg.pt"),
            )
            self.assertEqual(
                segmentation.resolve_model_path("custom.pt", tmp), "custom.pt"
            )

    def test_help_exits_zero_without_cv2_or_ultralytics(self):
        proc = subprocess.run(
            [sys.executable, "segmentation.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--source", proc.stdout)
        self.assertIn("--road-top", proc.stdout)


class TestDemo(unittest.TestCase):
    def test_demo_runs_and_writes_ppm(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "demo.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT)},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("#3 car 90%", proc.stdout)
            self.assertIn("#4 bus 59%", proc.stdout)
            ppm = Path(tmp) / "demo_frame.ppm"
            data = ppm.read_bytes()
            header, _, pixels = data.partition(b"255\n")
            self.assertTrue(header.startswith(b"P6\n640 360\n"))
            self.assertEqual(len(pixels), 640 * 360 * 3)


if __name__ == "__main__":
    unittest.main()
