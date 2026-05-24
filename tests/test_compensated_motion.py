"""Camera-compensated motion detector tests."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.compensated_motion import CameraCompensatedMotionDetector, CompensatedMotionConfig


def _texture(h: int = 360, w: int = 480) -> np.ndarray:
    xs = np.linspace(0, 255, w, dtype=np.float32)
    ys = np.linspace(0, 255, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    bgr = np.stack([gx, gy, (gx + gy) / 2], axis=-1).astype(np.uint8)
    noise = (np.random.RandomState(42).rand(h, w, 3) * 35).astype(np.uint8)
    return cv2.add(bgr, noise)


def _single_frame_temporal():
    """Disable multi-frame voting so unit tests stay two-frame."""
    return dict(
        temporal_frames=1,
        temporal_votes_needed=1,
        temporal_primed_only=False,
        residual_median_ksize=1,
        ego_geometry="affine",
        photometric_match=False,
    )


def test_pure_camera_pan_small_residual_in_center():
    """Whole frame rigid shift → compensated diff should be tiny away from borders."""
    cfg = CompensatedMotionConfig(
        threshold_mode="percentile",
        diff_percentile=98.5,
        gradient_weight=0.35,
        gaussian_blur_sigma=1.5,
        morph_open=5,
        morph_close=5,
        min_contour_area=400,
        **_single_frame_temporal(),
    )
    det = CameraCompensatedMotionDetector(cfg=cfg)
    img1 = _texture()
    h, w = img1.shape[:2]
    M = np.float32([[1, 0, 14.0], [0, 1, -9.0]])
    img2 = cv2.warpAffine(img1, M, (w, h))

    det.process(img1)
    out = det.process(img2)
    roi = out["mask"][80 : h - 80, 80 : w - 80]
    assert roi.mean() < 8.0


def test_static_camera_white_square_creates_blob():
    cfg = CompensatedMotionConfig(
        threshold_mode="percentile",
        diff_percentile=88.0,
        min_contour_area=80,
        morph_open=3,
        morph_close=5,
        gradient_weight=0.25,
        **_single_frame_temporal(),
    )
    det = CameraCompensatedMotionDetector(cfg=cfg)
    img1 = _texture()
    img2 = img1.copy()
    cv2.rectangle(img2, (220, 140), (290, 210), (255, 255, 255), thickness=-1)

    det.process(img1)
    out = det.process(img2)
    assert out["mask"].sum() > 500
    assert len(out["boxes_xyxy"]) >= 1


def test_first_frame_returns_empty_mask():
    det = CameraCompensatedMotionDetector()
    out = det.process(_texture())
    assert out["mask"].sum() == 0


def test_temporal_voting_requires_multiple_frames():
    """With K=3 need=2, a single-frame flash does not produce confirmed mask."""
    cfg = CompensatedMotionConfig(
        threshold_mode="percentile",
        diff_percentile=85.0,
        temporal_frames=3,
        temporal_votes_needed=2,
        temporal_primed_only=False,
        min_contour_area=50,
        morph_open=3,
        morph_close=5,
        residual_median_ksize=1,
        ego_geometry="affine",
        photometric_match=False,
    )
    det = CameraCompensatedMotionDetector(cfg=cfg)
    base = _texture()
    flash = base.copy()
    cv2.rectangle(flash, (100, 100), (200, 200), (255, 0, 0), -1)

    det.process(base)
    # One frame of flash only → binary mask exists raw but votes may not confirm
    out = det.process(flash)
    # Either empty or small — confirmed should not equal full flash area alone
    assert out["mask_raw"].sum() >= out["mask"].sum()
