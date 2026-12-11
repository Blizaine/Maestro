"""Focused, model-free coverage for Studio's local image selection backend."""
from __future__ import annotations

import base64
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image


APP_ROOT = Path(__file__).resolve().parents[1] / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from services import studio_image_selection as selection


class ManagedSourceUrlTests(unittest.TestCase):
    def test_accepts_gallery_upload_and_legacy_default_file_urls(self):
        self.assertEqual(
            selection.parse_managed_source_url(
                "/api/v1/file/_director_assets/project/ref/hero%20image.png?workspace=Saved%20A"
            ),
            selection.ManagedImageSource(
                kind="file",
                filename="_director_assets/project/ref/hero image.png",
                workspace="Saved A",
            ),
        )
        self.assertEqual(
            selection.parse_managed_source_url("/api/v1/file/hero.png"),
            selection.ManagedImageSource(kind="file", filename="hero.png"),
        )
        self.assertEqual(
            selection.parse_managed_source_url("/api/v1/uploads/reference%20photo.png"),
            selection.ManagedImageSource(kind="upload", filename="reference photo.png"),
        )

    def test_rejects_raw_external_and_traversal_paths(self):
        invalid = (
            r"C:\Users\sample\outputs\hero.png",
            "https://localhost/api/v1/uploads/hero.png",
            "/uploads/hero.png",
            "/api/v1/file/../secret.png?workspace=default",
            "/api/v1/file/%2e%2e/secret.png?workspace=default",
            "/api/v1/uploads/subdir%2Fhero.png",
            "/api/v1/file/hero.png?workspace=default&extra=1",
            "/api/v1/file/hero.png?workspace=one&workspace=two",
            "/api/v1/uploads/hero.png?v=2",
            "/api/v1/file/hero.png#preview",
        )
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(selection.StudioImageSelectionError):
                selection.parse_managed_source_url(value)


class SegmentRequestValidationTests(unittest.TestCase):
    def test_accepts_normalized_multi_click_prompts(self):
        mode, points = selection.validate_segment_request({
            "mode": "point",
            "points": [
                {"x": 0.0, "y": 1.0, "label": 1},
                {"x": 0.75, "y": 0.4, "label": 1},
                {"x": 0.9, "y": 0.5, "label": 0},
            ],
        })
        self.assertEqual(mode, "point")
        self.assertEqual(points, [(0.0, 1.0, 1), (0.75, 0.4, 1), (0.9, 0.5, 0)])
        self.assertEqual(selection.validate_segment_request({"mode": "discover"}), ("discover", []))

    def test_rejects_bad_modes_coordinates_labels_and_point_counts(self):
        invalid = (
            {"mode": [], "points": []},
            {"mode": "point", "points": []},
            {"mode": "point", "points": [{"x": 0.1, "y": 0.2, "label": 0}]},
            {"mode": "point", "points": [{"x": True, "y": 0.2, "label": 1}]},
            {"mode": "point", "points": [{"x": float("nan"), "y": 0.2, "label": 1}]},
            {"mode": "point", "points": [{"x": 1.01, "y": 0.2, "label": 1}]},
            {"mode": "point", "points": [{"x": 0.1, "y": 0.2, "label": True}]},
            {
                "mode": "point",
                "points": [{"x": 0.1, "y": 0.2, "label": 1}] * (selection.MAX_POINTS + 1),
            },
            {"mode": "discover", "points": [{"x": 0.1, "y": 0.2, "label": 1}]},
        )
        for body in invalid:
            with self.subTest(body=body), self.assertRaises(selection.StudioImageSelectionError):
                selection.validate_segment_request(body)


class PreviewImageTests(unittest.TestCase):
    def test_exif_orientation_is_applied_before_the_preview_edge_cap(self):
        exif = Image.Exif()
        exif[274] = 6
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "oriented.jpg"
            Image.new("RGB", (1200, 600), "orange").save(image_path, exif=exif)
            preview, _key = selection._load_preview_image(image_path)
            try:
                self.assertEqual(preview.size, (384, 768))
                self.assertLessEqual(max(preview.size), selection.MAX_PREVIEW_EDGE)
            finally:
                preview.close()

    def test_byte_and_pixel_limits_fail_with_actionable_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "small.png"
            Image.new("RGB", (8, 8), "blue").save(image_path)
            with mock.patch.object(selection, "MAX_SOURCE_BYTES", 1):
                with self.assertRaisesRegex(selection.StudioImageSelectionError, "32 MB"):
                    selection._load_preview_image(image_path)
            with mock.patch.object(selection, "MAX_SOURCE_PIXELS", 20):
                with self.assertRaisesRegex(selection.StudioImageSelectionError, "40 megapixel"):
                    selection._load_preview_image(image_path)


class SharedGpuLockTests(unittest.TestCase):
    def test_busy_generation_returns_without_loading_the_predictor(self):
        selector = selection.StudioImageSelector()
        lock = __import__("threading").Lock()
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "small.png"
            Image.new("RGB", (8, 8), "blue").save(image_path)
            with mock.patch.object(selector, "_ensure_assets"):
                with lock:
                    with self.assertRaises(selection.StudioImageSelectionError) as caught:
                        selector.segment(
                            image_path,
                            "point",
                            [(0.5, 0.5, 1)],
                            gpu_lock=lock,
                        )
        self.assertEqual(caught.exception.status_code, 409)
        self.assertIsNone(selector._predictor)


class CandidateResponseTests(unittest.TestCase):
    def test_native_iou_logits_are_returned_as_normalized_scores(self):
        self.assertAlmostEqual(selection._sigmoid_score(-1.23), 0.2262, places=4)
        self.assertAlmostEqual(selection._sigmoid_score(4.38), 0.9876, places=4)
        self.assertEqual(selection.DISCOVERY_GRID_SIZE, 8)

    def test_point_candidates_are_distinct_sorted_and_png_is_white_with_alpha(self):
        selected = []
        positive = ((0.5, 0.5, 1),)
        part = np.zeros((12, 12), dtype=bool)
        part[3:9, 3:9] = True
        whole = np.zeros((12, 12), dtype=bool)
        whole[1:11, 1:11] = True
        duplicate = whole.copy()
        outside = np.zeros((12, 12), dtype=bool)

        for mask, score in ((part, 0.85), (whole, 0.7), (duplicate, 0.6), (outside, 0.99)):
            selection._add_candidate(
                selected,
                mask,
                score,
                positive,
                width=12,
                height=12,
                limit=selection.MAX_POINT_MASKS,
            )

        result = selection._format_response(12, 12, selected)
        self.assertEqual((result["width"], result["height"]), (12, 12))
        self.assertEqual(len(result["masks"]), 2)
        self.assertGreater(result["masks"][0]["score"], result["masks"][1]["score"])
        self.assertAlmostEqual(result["masks"][0]["area"], 36 / 144)
        encoded = base64.b64decode(result["masks"][0]["png"])
        with Image.open(io.BytesIO(encoded)) as overlay:
            self.assertEqual(overlay.mode, "RGBA")
            self.assertEqual(overlay.size, (12, 12))
            self.assertEqual(overlay.getpixel((5, 5)), (255, 255, 255, 255))
            self.assertEqual(overlay.getpixel((0, 0)), (255, 255, 255, 0))

    def test_discovery_candidate_limit_stays_bounded_at_24(self):
        selected = []
        width = height = 100
        for row in range(5):
            for column in range(5):
                mask = np.zeros((height, width), dtype=bool)
                left, top = 2 + column * 19, 2 + row * 19
                mask[top:top + 8, left:left + 8] = True
                positive = (((left + 4) / (width - 1), (top + 4) / (height - 1), 1),)
                selection._add_candidate(
                    selected,
                    mask,
                    0.9 - (row * 5 + column) * 0.001,
                    positive,
                    width=width,
                    height=height,
                    limit=selection.MAX_DISCOVERY_MASKS,
                )
        self.assertEqual(len(selected), 24)


if __name__ == "__main__":
    unittest.main()
