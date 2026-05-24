"""Tests for log-luminance event mimic."""

import numpy as np

from trackers.log_event_motion import LogEventMotionDetector


def test_log_event_finds_moving_bright_blob():
    det = LogEventMotionDetector(thresh=0.08, downscale=2, min_area=4, persist_frames=1)
    H, W = 240, 320
    base = np.zeros((H, W, 3), dtype=np.uint8)
    det.update(base)
    f2 = base.copy()
    cv2 = __import__("cv2")
    cv2.circle(f2, (160, 120), 8, (220, 220, 220), -1)
    boxes = det.update(f2)
    assert len(boxes) >= 1
    b = boxes[0]
    assert 120 <= 0.5 * (b.x1 + b.x2) <= 200
    assert 80 <= 0.5 * (b.y1 + b.y2) <= 160


def test_persist_or_over_recent_window():
    det = LogEventMotionDetector(thresh=0.08, downscale=2, min_area=4, persist_frames=3)
    H, W = 120, 160
    z = np.zeros((H, W, 3), dtype=np.uint8)
    det.update(z)
    import cv2
    flash = z.copy()
    cv2.circle(flash, (80, 60), 6, (200, 200, 200), -1)
    assert len(det.update(flash)) >= 1
