"""Synthetic-motion sanity checks for RobustAffineEgoMotion."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.ego_motion import RobustAffineEgoMotion, RobustEgoMotionConfig


def _textured(h: int = 480, w: int = 640) -> np.ndarray:
    xs = np.linspace(0, 255, w, dtype=np.float32)
    ys = np.linspace(0, 255, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    bgr = np.stack(
        [gx, gy, (gx + gy) / 2], axis=-1
    ).astype(np.uint8)
    noise = (np.random.RandomState(1).rand(h, w, 3) * 40).astype(np.uint8)
    return cv2.add(bgr, noise)


def test_recovers_translation_between_two_frames():
    cfg = RobustEgoMotionConfig(downscale=1, smooth_alpha=0.0, min_inlier_ratio=0.15)
    ego = RobustAffineEgoMotion(cfg)
    img1 = _textured()
    dx, dy = 12.0, -7.0
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    img2 = cv2.warpAffine(img1, M, (img1.shape[1], img1.shape[0]))

    H0, _ = ego.estimate(img1)
    assert np.allclose(H0, np.eye(2, 3))

    H1, st = ego.estimate(img2)
    assert not st.used_fallback_identity
    assert abs(H1[0, 2] - dx) < 2.5
    assert abs(H1[1, 2] - dy) < 2.5


def test_identity_on_static_repeat_frame():
    cfg = RobustEgoMotionConfig(downscale=1, smooth_alpha=0.0)
    ego = RobustAffineEgoMotion(cfg)
    img = _textured()
    ego.estimate(img)
    H, st = ego.estimate(img.copy())
    assert abs(H[0, 2]) < 0.5 and abs(H[1, 2]) < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
