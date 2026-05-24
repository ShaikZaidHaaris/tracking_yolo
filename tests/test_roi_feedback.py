"""Sanity tests for ROIFeedback.

We don't need a real YOLO; the ROIFeedback only requires a callable that
takes (image, conf=, imgsz=) and returns (N, 6) detections. We use a
stub that returns a single detection in the center of any crop it's given.
That way we can verify:
    1. ROIs are computed and YOLO is invoked once per Lost track.
    2. Returned dets are mapped back to global frame coordinates.
    3. NMS against the global pass suppresses duplicates.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.imm_filter import IMMFilter
from trackers.roi_feedback import ROIFeedback


class _StubTrack:
    def __init__(self, track_id, cx, cy, w, h, frame_id, state):
        self.track_id = track_id
        self.mean = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=float)
        # Grow cov a bit so the ROI has some sigma width.
        self.covariance = np.diag([16.0, 16.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.frame_id = frame_id
        self.state = state


def _stub_yolo_at_crop_center(crop, conf=0.05, imgsz=640):
    h, w = crop.shape[:2]
    # Always "find" a 30x30 box dead center of the crop.
    cx, cy = w / 2, h / 2
    bw, bh = 30, 30
    return np.array([[cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2, 0.7, 0]])


def test_roi_passes_run_per_lost_track_and_remap_global():
    from trackers.basetrack import TrackState
    rf = ROIFeedback(yolo=_stub_yolo_at_crop_center,
                     min_size=128, max_size=256,
                     select_states=(TrackState.Lost,),
                     max_rois=4)
    tracks = [
        _StubTrack(1, cx=600, cy=400, w=30, h=30, frame_id=99,
                   state=TrackState.Lost),
        _StubTrack(2, cx=1500, cy=800, w=40, h=40, frame_id=99,
                   state=TrackState.Lost),
        _StubTrack(3, cx=300, cy=200, w=30, h=30, frame_id=99,
                   state=TrackState.Tracked),  # NOT Lost -> skipped
    ]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    extras = rf(frame, tracks, global_dets=np.zeros((0, 6)))

    assert rf.n_rois_run == 2                        # only 2 Lost tracks
    assert len(extras) == 2

    # Each rescue det should sit close to the corresponding track center
    # (the stub puts the box at the crop center, which is the predicted
    # center clamped to frame bounds).
    for det in extras:
        cx = (det[0] + det[2]) / 2
        cy = (det[1] + det[3]) / 2
        # within 1px of one of the predicted centers
        assert min(abs(cx - 600) + abs(cy - 400),
                   abs(cx - 1500) + abs(cy - 800)) < 2.0


def test_roi_dedup_against_global_pass():
    """If the global pass already produced a det at the same location,
    the rescue det must be suppressed."""
    from trackers.basetrack import TrackState
    rf = ROIFeedback(yolo=_stub_yolo_at_crop_center,
                     min_size=128, max_size=256,
                     select_states=(TrackState.Lost,),
                     max_rois=2, nms_iou=0.4)
    tracks = [
        _StubTrack(1, cx=600, cy=400, w=30, h=30, frame_id=99,
                   state=TrackState.Lost),
    ]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Global pass has a detection right where the stub will output.
    global_dets = np.array([[585, 385, 615, 415, 0.6, 0]])
    extras = rf(frame, tracks, global_dets=global_dets)
    assert len(extras) == 0


def test_no_lost_tracks_no_work():
    from trackers.basetrack import TrackState
    rf = ROIFeedback(yolo=_stub_yolo_at_crop_center,
                     select_states=(TrackState.Lost,))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    extras = rf(frame, [], np.zeros((0, 6)))
    assert len(extras) == 0
    assert rf.n_rois_run == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
