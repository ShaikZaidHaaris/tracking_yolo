"""Batched-crop inference path through EventDiscovery and ROIFeedback.

The performance win is verified by call-count assertions: an N-crop frame
should produce ONE `predict_batch` call, not N `__call__` calls.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cv2 = pytest.importorskip("cv2")

from trackers.event_discovery import EventDiscoveryDetector
from trackers.log_event_motion import ActivityBox
from trackers.roi_feedback import ROIFeedback
from trackers.tiled_inference import _Tile


# ---------------------------------------------------------------------------
# Stub YOLOs
# ---------------------------------------------------------------------------
class _BatchYolo:
    """Supports both single and batched calls; counts each."""

    def __init__(self):
        self.n_single = 0
        self.n_batch_calls = 0
        self.n_batched_items = 0

    def __call__(self, frame, conf=None, imgsz=None):
        self.n_single += 1
        h, w = frame.shape[:2]
        cx, cy = w / 2, h / 2
        return np.array([[cx - 8, cy - 8, cx + 8, cy + 8, 0.9, 0]])

    def predict_batch(self, items, conf=None, imgsz=None):
        self.n_batch_calls += 1
        self.n_batched_items += len(items)
        out = []
        for crop, x0, y0 in items:
            h, w = crop.shape[:2]
            cx, cy = x0 + w / 2, y0 + h / 2
            out.append(np.array([[cx - 8, cy - 8, cx + 8, cy + 8, 0.9, 0]]))
        return out


class _SingleOnlyYolo:
    """No predict_batch — exercises the fallback path."""

    def __init__(self):
        self.n_single = 0

    def __call__(self, frame, conf=None, imgsz=None):
        self.n_single += 1
        h, w = frame.shape[:2]
        cx, cy = w / 2, h / 2
        return np.array([[cx - 8, cy - 8, cx + 8, cy + 8, 0.9, 0]])


class _DummyMotion:
    """Stand-in motion detector emitting fixed activity boxes."""

    def __init__(self, boxes):
        self.thresh = 0.1
        self._last_delta = None
        self._boxes = boxes

    def update(self, frame_bgr):
        return list(self._boxes)


# ---------------------------------------------------------------------------
# EventDiscovery: many crops collapse into ONE batched YOLO call
# ---------------------------------------------------------------------------
def test_event_discovery_batches_all_crops_in_one_call():
    yolo = _BatchYolo()
    boxes = [
        ActivityBox(100, 100, 300, 300, 5.0),
        ActivityBox(500, 100, 700, 300, 4.0),
        ActivityBox(900, 100, 1100, 300, 3.0),
    ]
    det = EventDiscoveryDetector(
        yolo=yolo,
        crop_yolo=yolo,
        full_pass=True,
        full_pass_imgsz=640,
        max_rois=8,
        motion_detector=_DummyMotion(boxes),
    )
    det.set_track_priors([(640, 360)])  # one track-tile guaranteed
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    _ = det(frame)
    # 1 full-frame __call__ + 1 batched call for tile + 1 batched call for events
    assert yolo.n_single == 1, "exactly one full-frame __call__"
    assert yolo.n_batch_calls == 2, "tile + event crops batched separately"
    assert yolo.n_batched_items >= 3


def test_event_discovery_fallback_when_no_predict_batch():
    """Old-style YOLO callable still works — one __call__ per crop."""
    yolo = _SingleOnlyYolo()
    boxes = [ActivityBox(100, 100, 300, 300, 5.0),
             ActivityBox(500, 100, 700, 300, 4.0)]
    det = EventDiscoveryDetector(
        yolo=yolo, crop_yolo=yolo, full_pass=True, full_pass_imgsz=640,
        max_rois=8, motion_detector=_DummyMotion(boxes),
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _ = det(frame)
    # 1 full + 2 event crops (no track tiles since no priors set)
    assert yolo.n_single == 3


# ---------------------------------------------------------------------------
# ROIFeedback: all rescue crops collapse into ONE batched call
# ---------------------------------------------------------------------------
class _FakeTrack:
    """Stand-in STrack — only the fields ROIFeedback reads."""

    def __init__(self, track_id, cx, cy, w, h, state=2):
        self.track_id = track_id
        self.mean = np.array([cx, cy, w, h], dtype=float)
        # Big sigma => deterministic large ROI
        self.covariance = np.diag([20.0, 20.0, 1.0, 1.0])
        self.state = state


def test_roi_feedback_batches_all_rois_in_one_call():
    yolo = _BatchYolo()
    fb = ROIFeedback(yolo=yolo, max_rois=5, select_states=(2,))
    tracks = [
        _FakeTrack(1, 200, 200, 60, 60),
        _FakeTrack(2, 600, 400, 60, 60),
        _FakeTrack(3, 1000, 500, 60, 60),
    ]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    rescued = fb(frame, tracks, np.zeros((0, 6)))
    assert yolo.n_batch_calls == 1
    assert yolo.n_batched_items == 3
    assert yolo.n_single == 0
    assert len(rescued) > 0


def test_roi_feedback_no_rois_no_call():
    yolo = _BatchYolo()
    fb = ROIFeedback(yolo=yolo, max_rois=5, select_states=(2,))
    # No tracks => no rescue calls
    rescued = fb(np.zeros((100, 100, 3), np.uint8), [], np.zeros((0, 6)))
    assert len(rescued) == 0
    assert yolo.n_batch_calls == 0
    assert yolo.n_batched_items == 0
