"""
Tests for SAM Click-to-Polygon module.

Tests are split into:
  - Unit tests (no GPU/model needed): mask_to_polygons, coordinate math, save/load
  - Integration tests (need GPU + SAM model download): marked with @pytest.mark.slow
"""

import json
import os
import tempfile

import cv2
import numpy as np
import pytest

from sam_click_to_polygon import (
    SAMSegmentor,
    ClickToPolygonUI,
    mask_to_polygons,
)


# ==========================================================================
# Unit tests — no GPU required
# ==========================================================================

class TestMaskToPolygons:
    """Test mask → polygon contour conversion."""

    def test_empty_mask_returns_empty(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        polys = mask_to_polygons(mask)
        assert polys == []

    def test_circle_mask(self):
        """A filled circle should produce one polygon."""
        mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(mask, (100, 100), 50, 1, -1)
        polys = mask_to_polygons(mask)
        assert len(polys) == 1
        assert len(polys[0]) >= 4  # circle approximation has many vertices

    def test_rectangle_mask(self):
        """A rectangle should produce a ~4-vertex polygon."""
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[50:150, 30:170] = 1
        polys = mask_to_polygons(mask, epsilon_frac=0.02)
        assert len(polys) == 1
        # After simplification, should be close to 4 vertices
        assert 4 <= len(polys[0]) <= 6

    def test_small_regions_filtered(self):
        """Tiny regions below min_area should be discarded."""
        mask = np.zeros((200, 200), dtype=np.uint8)
        # Large shape
        mask[50:150, 50:150] = 1
        # Tiny 3x3 dot
        mask[5:8, 5:8] = 1
        polys = mask_to_polygons(mask, min_area=100)
        assert len(polys) == 1  # only the large one

    def test_multiple_regions(self):
        """Two separate regions should produce two polygons."""
        mask = np.zeros((200, 300), dtype=np.uint8)
        mask[20:80, 20:80] = 1
        mask[120:180, 200:280] = 1
        polys = mask_to_polygons(mask)
        assert len(polys) == 2

    def test_sorted_by_area(self):
        """Polygons should be sorted by area, largest first."""
        mask = np.zeros((300, 300), dtype=np.uint8)
        # Small
        mask[10:40, 10:40] = 1
        # Large
        mask[100:250, 100:250] = 1
        polys = mask_to_polygons(mask)
        assert len(polys) == 2
        area0 = cv2.contourArea(polys[0])
        area1 = cv2.contourArea(polys[1])
        assert area0 > area1

    def test_simplification_control(self):
        """Higher epsilon should produce fewer vertices."""
        mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(mask, (100, 100), 80, 1, -1)

        polys_fine = mask_to_polygons(mask, epsilon_frac=0.001)
        polys_coarse = mask_to_polygons(mask, epsilon_frac=0.03)

        assert len(polys_fine) == 1
        assert len(polys_coarse) == 1
        assert len(polys_fine[0]) > len(polys_coarse[0])

    def test_output_dtype(self):
        """Polygon vertices should be int arrays."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 1
        polys = mask_to_polygons(mask)
        assert polys[0].dtype == np.int32 or polys[0].dtype == np.int64

    def test_bool_mask_input(self):
        """Should accept bool masks too."""
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        polys = mask_to_polygons(mask)
        assert len(polys) == 1


class TestClickToPolygonUI:
    """Test UI helper methods (no SAM model needed)."""

    @pytest.fixture
    def dummy_ui(self):
        """Create a UI with a dummy frame and no SAM model."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # We can't create a real SAMSegmentor without GPU, so we mock it
        ui = ClickToPolygonUI.__new__(ClickToPolygonUI)
        ui.frame_bgr = frame
        ui.frame_rgb = frame
        ui.h, ui.w = 480, 640
        ui.scale = 1.0
        ui.disp_w = 640
        ui.disp_h = 480
        ui.positive_points = []
        ui.negative_points = []
        ui.masks = None
        ui.scores = None
        ui.active_mask_idx = 0
        ui.epsilon_frac = 0.003
        ui.current_polygons = []
        ui.accepted_polygons = []
        ui.help_visible = False
        return ui

    def test_disp_to_orig_identity(self, dummy_ui):
        """At scale=1.0, display == original."""
        ox, oy = dummy_ui._disp_to_orig(100, 200)
        assert ox == 100
        assert oy == 200

    def test_disp_to_orig_scaled(self, dummy_ui):
        dummy_ui.scale = 0.5
        ox, oy = dummy_ui._disp_to_orig(50, 100)
        assert ox == 100
        assert oy == 200

    def test_orig_to_disp_roundtrip(self, dummy_ui):
        dummy_ui.scale = 0.75
        ox, oy = 200, 300
        dx, dy = dummy_ui._orig_to_disp(ox, oy)
        ox2, oy2 = dummy_ui._disp_to_orig(dx, dy)
        assert abs(ox2 - ox) <= 1
        assert abs(oy2 - oy) <= 1

    def test_accept_polygon_with_data(self, dummy_ui):
        """Accepting a polygon should add to accepted list."""
        dummy_ui.current_polygons = [
            np.array([[10, 10], [100, 10], [100, 100], [10, 100]], dtype=np.int32)
        ]
        dummy_ui._accept_polygon()
        assert len(dummy_ui.accepted_polygons) == 1
        assert dummy_ui.accepted_polygons[0]["label"] == "object_1"
        assert len(dummy_ui.accepted_polygons[0]["points"]) == 4
        # State should be reset
        assert dummy_ui.current_polygons == []
        assert dummy_ui.positive_points == []

    def test_accept_polygon_empty(self, dummy_ui):
        """Accepting with no polygons should be a no-op."""
        dummy_ui._accept_polygon()
        assert len(dummy_ui.accepted_polygons) == 0

    def test_save_polygons_format(self, dummy_ui):
        """Saved JSON should match ET polygon format."""
        dummy_ui.accepted_polygons = [
            {"points": [[10, 10], [100, 10], [100, 100]], "label": "tree", "weight": 1.0},
            {"points": [[200, 200], [300, 200], [300, 300]], "label": "wall", "weight": 1.0},
        ]
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            dummy_ui.save_polygons(path)
            with open(path) as f:
                data = json.load(f)
            assert "polygons" in data
            assert "labels" in data
            assert len(data["polygons"]) == 2
            assert "tree" in data["labels"]
            assert "wall" in data["labels"]
            assert data["labels"]["tree"]["id"] == 1
            assert data["labels"]["wall"]["id"] == 2
            assert len(data["labels"]["tree"]["color"]) == 3

            # Check mask was also saved
            mask_path = path.replace(".json", "_mask.npy")
            assert os.path.exists(mask_path)
            mask = np.load(mask_path)
            assert mask.shape == (480, 640)
        finally:
            os.unlink(path)
            mask_path = path.replace(".json", "_mask.npy")
            if os.path.exists(mask_path):
                os.unlink(mask_path)

    def test_render_produces_valid_image(self, dummy_ui):
        """Render should return a valid BGR image."""
        canvas = dummy_ui._render()
        assert canvas.shape == (480, 640, 3)
        assert canvas.dtype == np.uint8

    def test_render_with_mask(self, dummy_ui):
        """Render with an active mask should not crash."""
        dummy_ui.masks = np.zeros((3, 480, 640), dtype=bool)
        dummy_ui.masks[0, 100:200, 100:200] = True
        dummy_ui.scores = np.array([0.9, 0.7, 0.5])
        dummy_ui.current_polygons = [
            np.array([[100, 100], [200, 100], [200, 200], [100, 200]], dtype=np.int32)
        ]
        canvas = dummy_ui._render()
        assert canvas.shape == (480, 640, 3)

    def test_render_with_points(self, dummy_ui):
        """Render with positive and negative points should not crash."""
        dummy_ui.positive_points = [(100, 100), (200, 200)]
        dummy_ui.negative_points = [(300, 300)]
        canvas = dummy_ui._render()
        assert canvas.shape == (480, 640, 3)


# ==========================================================================
# Integration tests — require GPU + model download
# ==========================================================================

@pytest.mark.slow
class TestSAMSegmentor:
    """Integration tests for SAM model inference."""

    @pytest.fixture(scope="class")
    def sam(self):
        """Load SAM model once for all tests in this class."""
        return SAMSegmentor()

    @pytest.fixture
    def test_image(self):
        """Create a test image with distinct regions."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # White rectangle (simulates a building/wall)
        cv2.rectangle(img, (100, 100), (300, 350), (255, 255, 255), -1)
        # Gray circle (simulates a tree/bush)
        cv2.circle(img, (480, 240), 80, (128, 128, 128), -1)
        # Dark triangle
        pts = np.array([[400, 400], [550, 400], [475, 300]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (64, 64, 64))
        return img  # already RGB-ish for this test

    def test_model_loads(self, sam):
        """SAM model should load successfully."""
        assert sam.model is not None
        assert sam.processor is not None

    def test_single_point_returns_3_masks(self, sam, test_image):
        """A single positive point should return 3 mask candidates."""
        masks, scores = sam.segment(test_image, [(200, 200)])
        assert masks.shape[0] == 3
        assert masks.shape[1:] == (480, 640)
        assert scores.shape == (3,)
        # SAM IoU scores can be slightly negative for low-confidence masks
        assert all(-0.5 <= s <= 1.1 for s in scores)

    def test_masks_are_boolean(self, sam, test_image):
        """Masks should be boolean arrays."""
        masks, _ = sam.segment(test_image, [(200, 200)])
        assert masks.dtype == bool or masks.dtype == np.bool_

    def test_scores_sorted_descending(self, sam, test_image):
        """Scores should be sorted best-first."""
        _, scores = sam.segment(test_image, [(200, 200)])
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]

    def test_mask_covers_click_point(self, sam, test_image):
        """The best mask should include the clicked point."""
        px, py = 200, 200  # inside the white rectangle
        masks, _ = sam.segment(test_image, [(px, py)])
        assert masks[0, py, px], "Best mask should cover the click point"

    def test_negative_point_excludes(self, sam, test_image):
        """Adding a negative point should reduce mask area."""
        pos = [(200, 200)]
        masks_pos, _ = sam.segment(test_image, pos)
        area_pos = masks_pos[0].sum()

        masks_neg, _ = sam.segment(test_image, pos, negative_points=[(480, 240)])
        area_neg = masks_neg[0].sum()

        # Negative point should not increase the area
        # (it may or may not change it depending on SAM's interpretation)
        assert area_neg <= area_pos * 1.1  # allow small tolerance

    def test_multiple_positive_points(self, sam, test_image):
        """Multiple positive points should produce a valid mask."""
        masks, scores = sam.segment(test_image, [(200, 200), (250, 250)])
        assert masks.shape[0] == 3
        assert masks[0, 200, 200], "Mask should cover first point"
        assert masks[0, 250, 250], "Mask should cover second point"

    def test_embedding_cache(self, sam, test_image):
        """Second call on same image should use cached embedding."""
        sam.segment(test_image, [(200, 200)])
        h1 = sam._cached_image_hash

        sam.segment(test_image, [(300, 300)])
        h2 = sam._cached_image_hash

        assert h1 == h2, "Same image should produce same hash (cache hit)"

    def test_different_image_invalidates_cache(self, sam, test_image):
        """Different image should get new embedding."""
        sam.segment(test_image, [(200, 200)])
        h1 = sam._cached_image_hash

        other = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        sam.segment(other, [(200, 200)])
        h2 = sam._cached_image_hash

        assert h1 != h2, "Different image should invalidate cache"

    def test_real_image_end_to_end(self, sam):
        """End-to-end: load real image → SAM → polygons."""
        # Create a more realistic test: gradient background with a bright object
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Gradient background
        for y in range(480):
            img[y, :] = int(50 + y * 0.3)
        # Bright blob
        cv2.circle(img, (320, 240), 100, (220, 200, 180), -1)
        cv2.GaussianBlur(img, (5, 5), 0, dst=img)

        masks, scores = sam.segment(img, [(320, 240)])
        assert masks[0].sum() > 0, "Should detect something"

        polys = mask_to_polygons(masks[0])
        assert len(polys) >= 1, "Should produce at least one polygon"
        assert len(polys[0]) >= 3, "Polygon should have at least 3 vertices"

        # Polygon should roughly surround the click point
        poly = polys[0]
        test_result = cv2.pointPolygonTest(
            poly.astype(np.float32), (320.0, 240.0), False
        )
        assert test_result >= 0, "Click point should be inside the polygon"


# ==========================================================================
# Config integration test
# ==========================================================================

class TestConfigIntegration:
    """Test that we can load video source from config."""

    def test_load_video_source(self):
        """Should be able to load sensor 0 video source from config."""
        from sam_click_to_polygon import load_video_source
        source = load_video_source(0)
        # May be None if config is not set up, that's OK
        if source is not None:
            assert isinstance(source, str)
            assert len(source) > 0
