"""Unit tests for color histogram ReID feature."""
import numpy as np
import cv2
from centroidtracker import compute_color_histogram, REID_COLOR_BINS


def make_solid_crop(bgr, size=(64, 64)):
    """Create a solid-color crop with full foreground mask."""
    crop = np.full((*size, 3), bgr, dtype=np.uint8)
    mask = np.full(size, 255, dtype=np.uint8)
    return crop, mask


def test_output_shape_and_dtype():
    crop, mask = make_solid_crop((0, 0, 255))  # red
    hist = compute_color_histogram(crop, mask)
    assert hist.shape == (REID_COLOR_BINS,), f"Expected ({REID_COLOR_BINS},), got {hist.shape}"
    assert hist.dtype == np.float32, f"Expected float32, got {hist.dtype}"
    print("[PASS] output shape and dtype")


def test_l2_normalized():
    crop, mask = make_solid_crop((0, 0, 255))  # red
    hist = compute_color_histogram(crop, mask)
    norm = np.linalg.norm(hist)
    assert abs(norm - 1.0) < 1e-6, f"Expected L2 norm ~1.0, got {norm}"
    print("[PASS] L2 normalized")


def test_distinct_colors():
    """Red, green, blue crops should produce distinct histograms."""
    red_crop, mask = make_solid_crop((0, 0, 255))    # BGR red
    green_crop, _ = make_solid_crop((0, 255, 0))      # BGR green
    blue_crop, _ = make_solid_crop((255, 0, 0))        # BGR blue

    h_red = compute_color_histogram(red_crop, mask)
    h_green = compute_color_histogram(green_crop, mask)
    h_blue = compute_color_histogram(blue_crop, mask)

    # Each should be non-zero
    assert np.linalg.norm(h_red) > 0.9
    assert np.linalg.norm(h_green) > 0.9
    assert np.linalg.norm(h_blue) > 0.9

    # Cosine similarity between different colors should be low
    sim_rg = float(h_red @ h_green)
    sim_rb = float(h_red @ h_blue)
    sim_gb = float(h_green @ h_blue)

    print(f"  cos(red, green)  = {sim_rg:.4f}")
    print(f"  cos(red, blue)   = {sim_rb:.4f}")
    print(f"  cos(green, blue) = {sim_gb:.4f}")

    # With S bins shared across solid colors, floor is higher
    # Real-world crops with varying saturation have better separation
    assert sim_rg < 0.85, f"Red-Green similarity too high: {sim_rg}"
    assert sim_rb < 0.85, f"Red-Blue similarity too high: {sim_rb}"
    assert sim_gb < 0.85, f"Green-Blue similarity too high: {sim_gb}"
    print("[PASS] distinct colors produce distinct histograms")


def test_same_color_similar():
    """Two crops of very similar color should have high similarity."""
    crop1, mask1 = make_solid_crop((0, 0, 200))   # red
    crop2, mask2 = make_solid_crop((0, 0, 210))   # slightly brighter red

    h1 = compute_color_histogram(crop1, mask1)
    h2 = compute_color_histogram(crop2, mask2)
    sim = float(h1 @ h2)
    print(f"  cos(red_200, red_210) = {sim:.4f}")
    assert sim > 0.9, f"Same-color similarity too low: {sim}"

    # Dark vs bright red should still be more similar than red vs blue
    crop3, mask3 = make_solid_crop((0, 0, 100))   # dark red
    h3 = compute_color_histogram(crop3, mask3)
    crop4, mask4 = make_solid_crop((255, 0, 0))   # blue
    h4 = compute_color_histogram(crop4, mask4)
    sim_dark_bright = float(h1 @ h3)
    sim_red_blue = float(h1 @ h4)
    print(f"  cos(red, dark_red) = {sim_dark_bright:.4f}")
    print(f"  cos(red, blue)     = {sim_red_blue:.4f}")
    assert sim_dark_bright > sim_red_blue, "Same-hue different-V should be more similar than different-hue"
    print("[PASS] same color produces similar histograms")


def test_none_mask_returns_zeros():
    crop, _ = make_solid_crop((0, 0, 255))
    hist = compute_color_histogram(crop, None)
    assert np.allclose(hist, 0), "Expected zeros for None mask"
    print("[PASS] None mask returns zeros")


def test_small_fg_returns_zeros():
    """Fewer than 10 foreground pixels → zero vector."""
    crop, _ = make_solid_crop((0, 0, 255), size=(64, 64))
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[0, :9] = 255  # only 9 fg pixels
    hist = compute_color_histogram(crop, mask)
    assert np.allclose(hist, 0), "Expected zeros for <10 fg pixels"
    print("[PASS] small foreground returns zeros")


def test_mask_selectivity():
    """Histogram should reflect only foreground pixels, not background."""
    # Half red (top), half blue (bottom)
    crop = np.zeros((64, 64, 3), dtype=np.uint8)
    crop[:32, :] = (0, 0, 255)   # top = red (BGR)
    crop[32:, :] = (255, 0, 0)   # bottom = blue (BGR)

    # Mask only top half (red)
    mask_top = np.zeros((64, 64), dtype=np.uint8)
    mask_top[:32, :] = 255

    # Mask only bottom half (blue)
    mask_bot = np.zeros((64, 64), dtype=np.uint8)
    mask_bot[32:, :] = 255

    h_top = compute_color_histogram(crop, mask_top)
    h_bot = compute_color_histogram(crop, mask_bot)

    # Full-red reference
    red_crop, red_mask = make_solid_crop((0, 0, 255))
    h_red_ref = compute_color_histogram(red_crop, red_mask)

    sim_top_red = float(h_top @ h_red_ref)
    sim_bot_red = float(h_bot @ h_red_ref)
    print(f"  cos(top_masked, pure_red) = {sim_top_red:.4f}")
    print(f"  cos(bot_masked, pure_red) = {sim_bot_red:.4f}")
    assert sim_top_red > 0.9, f"Top (red) mask should match red ref: {sim_top_red}"
    assert sim_bot_red < 0.8, f"Bot (blue) mask should NOT match red ref: {sim_bot_red}"
    print("[PASS] mask selectivity works correctly")


def test_concatenation_dimension():
    """Simulate the concatenation that happens at CSV save time."""
    fake_dinov2 = np.random.randn(384).astype(np.float32)
    fake_dinov2 /= np.linalg.norm(fake_dinov2)

    crop, mask = make_solid_crop((0, 0, 255))
    hist = compute_color_histogram(crop, mask)

    combined = np.concatenate([fake_dinov2, hist])
    assert combined.shape == (384 + REID_COLOR_BINS,), f"Expected ({384 + REID_COLOR_BINS},), got {combined.shape}"
    assert combined.dtype == np.float32
    print(f"[PASS] concatenation produces {combined.shape[0]}-dim vector (384 dino + {REID_COLOR_BINS} color)")


def test_mask_crop_for_reid_returns_tuple():
    """Verify _mask_crop_for_reid returns (masked_crop, fg_mask) tuple."""
    from unittest.mock import MagicMock
    from centroidtracker import CentroidTracker

    ct = MagicMock(spec=CentroidTracker)
    ct.fgmask = np.ones((100, 100), dtype=np.uint8) * 255  # all foreground
    ct.width = 200
    ct.height = 200

    crop = np.full((50, 50, 3), (0, 0, 255), dtype=np.uint8)
    bbox = [10, 10, 60, 60]

    # Call unbound method with ct as self
    result = CentroidTracker._mask_crop_for_reid(ct, crop, bbox)
    assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
    assert len(result) == 2, f"Expected 2 elements, got {len(result)}"
    masked_crop, fg_mask = result
    assert masked_crop.shape == crop.shape, f"Crop shape mismatch"
    assert fg_mask.shape == crop.shape[:2], f"Mask shape mismatch: {fg_mask.shape} vs {crop.shape[:2]}"
    print("[PASS] _mask_crop_for_reid returns (crop, mask) tuple")


def test_mask_crop_none_returns_tuple():
    """When fgmask is None, should return (crop, None)."""
    from unittest.mock import MagicMock
    from centroidtracker import CentroidTracker

    ct = MagicMock(spec=CentroidTracker)
    ct.fgmask = None

    crop = np.full((50, 50, 3), (0, 0, 255), dtype=np.uint8)
    bbox = [10, 10, 60, 60]

    result = CentroidTracker._mask_crop_for_reid(ct, crop, bbox)
    assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
    masked_crop, fg_mask = result
    assert np.array_equal(masked_crop, crop), "Crop should be unchanged"
    assert fg_mask is None, "Mask should be None"
    print("[PASS] _mask_crop_for_reid with None fgmask returns (crop, None)")


if __name__ == '__main__':
    print(f"REID_COLOR_BINS = {REID_COLOR_BINS}")
    print(f"Expected feature dim = {384 + REID_COLOR_BINS}")
    print()

    test_output_shape_and_dtype()
    test_l2_normalized()
    test_distinct_colors()
    test_same_color_similar()
    test_none_mask_returns_zeros()
    test_small_fg_returns_zeros()
    test_mask_selectivity()
    test_concatenation_dimension()
    test_mask_crop_for_reid_returns_tuple()
    test_mask_crop_none_returns_tuple()

    print("\n=== ALL TESTS PASSED ===")
