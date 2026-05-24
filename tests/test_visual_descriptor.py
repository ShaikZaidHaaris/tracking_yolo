"""Correctness + discrimination tests for the visual descriptor.

The descriptor is meant to be a tiebreaker for ID-switch reduction. To
trust it in matching, three properties must hold:

  1. Same scene, slightly different crop -> low cosine distance.
  2. Visually different crops -> noticeably higher cosine distance.
  3. Tiny crops -> wildcard descriptor (all zeros) -> distance 1.0
     (neutral) so IoU-only matching is preserved.
  4. Hu moments are translation- and scale-invariant on identical shapes.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.visual_descriptor import (
    VisualDescriptor,
    _bgr_to_hsv,
    _hu_moments,
    _orientation_hist8,
    cosine_distance,
    descriptor_cost_matrix,
    fuse_iou_descriptor,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _solid_bgr(h, w, color):
    """color is (b,g,r) tuple of 0-255 ints."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = color[0]
    img[..., 1] = color[1]
    img[..., 2] = color[2]
    return img


def _checker(h, w, fg=255, bg=0):
    img = np.full((h, w), bg, dtype=np.uint8)
    img[::2, ::2] = fg
    img[1::2, 1::2] = fg
    return np.stack([img, img, img], axis=-1)


# ---------------------------------------------------------------------------
# 1. Wildcard fallback for tiny crops
# ---------------------------------------------------------------------------
def test_tiny_crop_returns_wildcard():
    vd = VisualDescriptor(min_pixels=256)
    crop = _solid_bgr(8, 8, (200, 100, 50))   # 64 < 256 px
    feat = vd(crop)
    assert feat.shape == (vd.DIM,)
    assert np.allclose(feat, 0)


def test_zero_size_crop_returns_wildcard():
    vd = VisualDescriptor()
    feat = vd(np.zeros((0, 0, 3), dtype=np.uint8))
    assert np.allclose(feat, 0)


def test_wildcard_cosine_distance_is_neutral_one():
    a = np.zeros(VisualDescriptor.DIM, dtype=np.float32)
    b = np.random.RandomState(0).randn(VisualDescriptor.DIM).astype(np.float32)
    b /= np.linalg.norm(b)
    assert cosine_distance(a, b) == pytest.approx(1.0)
    assert cosine_distance(b, a) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Identical inputs -> identical descriptors -> distance 0
# ---------------------------------------------------------------------------
def test_identical_crops_have_zero_distance():
    vd = VisualDescriptor()
    crop = _solid_bgr(64, 64, (60, 120, 200))
    f1 = vd(crop)
    f2 = vd(crop.copy())
    assert cosine_distance(f1, f2) < 1e-6


# ---------------------------------------------------------------------------
# 3. Visually different crops -> meaningfully larger distance
# ---------------------------------------------------------------------------
def test_distinct_crops_are_far_apart():
    vd = VisualDescriptor()
    blue = _solid_bgr(64, 64, (200, 50, 50))
    red = _solid_bgr(64, 64, (50, 50, 200))
    checker = _checker(64, 64)

    d_same = cosine_distance(vd(blue), vd(blue.copy()))
    d_blue_red = cosine_distance(vd(blue), vd(red))
    d_blue_check = cosine_distance(vd(blue), vd(checker))

    assert d_same < 1e-6
    assert d_blue_red > 0.05, f"different colours should differ; got {d_blue_red}"
    assert d_blue_check > 0.05, f"texture vs solid should differ; got {d_blue_check}"


# ---------------------------------------------------------------------------
# 4. Slightly perturbed crop is still close (descriptor robustness)
# ---------------------------------------------------------------------------
def test_noise_perturbed_crop_remains_close():
    rng = np.random.RandomState(0)
    vd = VisualDescriptor()
    base = rng.randint(40, 80, size=(64, 64, 3), dtype=np.uint8)
    noisy = (base.astype(int) + rng.randint(-5, 6, size=base.shape)).clip(0, 255).astype(np.uint8)
    d = cosine_distance(vd(base), vd(noisy))
    # Very lenient: small noise should never push beyond 0.2 cosine distance.
    assert d < 0.2, f"small pixel noise should not blow up descriptor distance; got {d}"


# ---------------------------------------------------------------------------
# 5. Hu moments translation-invariant on identical shape
# ---------------------------------------------------------------------------
def test_hu_moments_translation_invariant():
    big = np.zeros((64, 64), dtype=np.uint8)
    big[10:30, 10:30] = 200    # 20x20 square at top-left
    shifted = np.zeros((64, 64), dtype=np.uint8)
    shifted[30:50, 30:50] = 200  # same square at bottom-right
    h1 = _hu_moments(big)
    h2 = _hu_moments(shifted)
    # First three Hu moments should match very tightly under translation.
    assert np.allclose(h1[:3], h2[:3], atol=1e-3), (h1[:3], h2[:3])


def test_hu_moments_scale_invariant():
    small = np.zeros((64, 64), dtype=np.uint8)
    small[20:30, 20:30] = 200    # 10x10 square
    big = np.zeros((128, 128), dtype=np.uint8)
    big[40:60, 40:60] = 200      # 20x20 square - same shape
    h1 = _hu_moments(small)
    h2 = _hu_moments(big)
    # First two Hu moments are the most numerically stable; tolerate 0.01
    # because pixel rasterisation introduces small noise at the 1% level
    # for tiny shapes (this is a known weakness of moment invariants on
    # small rasters, not a bug in the implementation).
    assert np.allclose(h1[:2], h2[:2], atol=0.01), (h1[:2], h2[:2])


# ---------------------------------------------------------------------------
# 6. Orientation histogram captures dominant edge direction
# ---------------------------------------------------------------------------
def test_orientation_histogram_horizontal_vs_vertical_edges():
    horiz = np.zeros((64, 64), dtype=np.uint8)
    horiz[30:34, :] = 255   # horizontal stripe -> vertical gradient -> bin near 90 deg
    vert = horiz.T
    ho = _orientation_hist8(horiz)
    vo = _orientation_hist8(vert)
    # Bins are 0,22.5,45,...,157.5. Horizontal stripe gradients are vertical
    # (angle ~ 90 deg), bin 4. Vertical stripes are horizontal (~0 deg), bin 0.
    assert ho.argmax() in (3, 4), f"horizontal stripe should peak near bin 4, got {ho.argmax()}"
    assert vo.argmax() in (0, 7), f"vertical stripe should peak near bin 0, got {vo.argmax()}"


# ---------------------------------------------------------------------------
# 7. extract_batch shape + clamping
# ---------------------------------------------------------------------------
def test_extract_batch_returns_correct_shape():
    vd = VisualDescriptor()
    frame = (np.random.RandomState(0).rand(200, 300, 3) * 255).astype(np.uint8)
    boxes = np.array([
        [10, 10, 60, 60, 0.9, 0],
        [-100, -100, 30, 30, 0.5, 0],   # OOB top-left, should clamp
        [250, 150, 1000, 1000, 0.5, 0], # OOB bottom-right, should clamp
        [50, 50, 51, 51, 0.5, 0],       # 1x1 px crop -> wildcard
    ])
    feats = vd.extract_batch(frame, boxes)
    assert feats.shape == (4, vd.DIM)
    # The 1x1 crop is below min_pixels -> wildcard
    assert np.allclose(feats[3], 0)
    # Real crops are unit-norm
    assert abs(np.linalg.norm(feats[0]) - 1.0) < 1e-3


# ---------------------------------------------------------------------------
# 8. descriptor_cost_matrix shape + wildcard handling
# ---------------------------------------------------------------------------
def test_cost_matrix_dimensions_and_wildcards():
    vd = VisualDescriptor()
    a = vd(_solid_bgr(64, 64, (200, 50, 50)))
    b = vd(_solid_bgr(64, 64, (50, 50, 200)))
    z = np.zeros(vd.DIM, dtype=np.float32)

    track_feats = np.stack([a, z])
    det_feats = np.stack([a, b, z])
    C = descriptor_cost_matrix(track_feats, det_feats)
    assert C.shape == (2, 3)
    # track 0 (red) vs det 0 (red) -> ~0
    assert C[0, 0] < 1e-3
    # track 0 (red) vs det 1 (blue) -> > 0
    assert C[0, 1] > 0.01
    # track 0 (red) vs det 2 (wildcard) -> exactly 1
    assert C[0, 2] == pytest.approx(1.0)
    # track 1 (wildcard) vs anything -> exactly 1
    assert np.allclose(C[1, :], 1.0)


# ---------------------------------------------------------------------------
# 9. fuse_iou_descriptor: descriptor never dominates IoU
# ---------------------------------------------------------------------------
def test_fuse_does_not_let_descriptor_dominate():
    iou_cost = np.array([[0.0]])         # perfect IoU -> cost 0
    desc_cost = np.array([[2.0]])        # worst possible cosine
    fused = fuse_iou_descriptor(iou_cost, desc_cost,
                                lambda_desc=0.25, max_desc_cost=0.6)
    # Descriptor is capped; with lambda=0.25 and capped at 0.6 -> contribution
    # is 0.25 * 1.0 = 0.25 max. Total cost is 0.75 * 0 + 0.25 * 1 = 0.25.
    assert fused[0, 0] == pytest.approx(0.25)


def test_fuse_perfect_descriptor_perfect_iou_zero_cost():
    iou_cost = np.array([[0.0]])
    desc_cost = np.array([[0.0]])
    fused = fuse_iou_descriptor(iou_cost, desc_cost, lambda_desc=0.25)
    assert fused[0, 0] == pytest.approx(0.0)


def test_fuse_wildcard_descriptor_still_uses_iou():
    """A wildcard-vs-anything cost is 1.0; with lambda 0.25 and cap 0.6,
    contribution = 0.25 * (1.0/0.6 clipped to 1) = 0.25. Pure-IoU cost
    stays the dominant factor."""
    iou_cost = np.array([[0.2]])         # decent IoU
    desc_cost = np.array([[1.0]])        # wildcard (or just neutral)
    fused = fuse_iou_descriptor(iou_cost, desc_cost,
                                lambda_desc=0.25, max_desc_cost=0.6)
    expected = 0.75 * 0.2 + 0.25 * 1.0
    assert fused[0, 0] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 10. Smoke test: full real-world-ish scenario.
# ---------------------------------------------------------------------------
def test_two_drones_swap_scenario_descriptor_breaks_tie():
    """Two boxes with equal IoU to two tracks but visually different
    appearance: the descriptor must steer matches the right way."""
    vd = VisualDescriptor()

    drone_a = _solid_bgr(40, 40, (50, 200, 50))   # green-ish
    drone_b = _solid_bgr(40, 40, (50, 50, 200))   # red-ish

    # Track-stored descriptors (history)
    track_feats = np.stack([vd(drone_a), vd(drone_b)])

    # Detections this frame: same two drones, but in arbitrary order
    det_feats = np.stack([vd(drone_b), vd(drone_a)])

    # IoU cost is symmetric and identical for both pairings (e.g. 0.4):
    iou_cost = np.full((2, 2), 0.4)

    desc_cost = descriptor_cost_matrix(track_feats, det_feats)
    fused = fuse_iou_descriptor(iou_cost, desc_cost,
                                lambda_desc=0.5, max_desc_cost=0.6)

    # Hungarian on `fused` should pair (0, 1) (track A <-> det A) and
    # (1, 0) (track B <-> det B). i.e. cost[0,1] < cost[0,0] and
    # cost[1,0] < cost[1,1].
    assert fused[0, 1] < fused[0, 0], fused
    assert fused[1, 0] < fused[1, 1], fused


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
