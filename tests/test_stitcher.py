"""Sanity tests for the tracklet stitcher.

Scenarios:
    1. A removed track and a kinematically-consistent new track born
       a few frames later get stitched (ID inherited).
    2. A new track that's nowhere near the predicted position is NOT
       stitched.
    3. A new track born after `memory_seconds` of no candidate is NOT
       stitched (memory has expired).
    4. Memory size is bounded by trim().
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.imm_filter import IMMFilter
from trackers.stitcher import TrackletStitcher


class _FakeTrack:
    """Stand-in for STrack that exposes only the fields the stitcher reads."""

    def __init__(self, track_id, mean, frame_id, imm_state, start_frame=None):
        self.track_id = track_id
        self.mean = np.asarray(mean, dtype=float)
        self.frame_id = frame_id
        self.imm_state = imm_state
        self.start_frame = frame_id if start_frame is None else start_frame


def _make_track(kf: IMMFilter, track_id, cx, cy, vx, vy, frame_id) -> _FakeTrack:
    state, mean, _ = kf.imm_initiate([cx, cy, 30.0, 30.0])
    # Inject a velocity into every per-mode mean (so prediction propagates).
    state["means"][:, 4] = vx
    state["means"][:, 5] = vy
    mean[4] = vx
    mean[5] = vy
    return _FakeTrack(track_id, mean, frame_id, state)


def test_stitcher_relinks_kinematically_consistent_birth():
    kf = IMMFilter()
    s = TrackletStitcher(imm_filter=kf, fps=30, memory_seconds=5.0,
                         max_mahalanobis=50.0)   # generous gate
    # A drone disappears at frame 100 at (500, 300) flying east at 6 px/frame.
    removed = _make_track(kf, track_id=42, cx=500, cy=300, vx=6.0, vy=0.0,
                          frame_id=100)
    s.remember([removed], frame_id=100)
    assert s.memory_size == 1

    # 12 frames later a new track is born right where it would have flown to.
    new_pos = (500 + 6 * 12, 300)
    new = _make_track(kf, track_id=99, cx=new_pos[0], cy=new_pos[1],
                      vx=6.0, vy=0.0, frame_id=112)
    new.start_frame = 112
    n = s.maybe_stitch([new], frame_id=112)
    assert n == 1
    assert new.track_id == 42       # ID inherited from the removed track
    assert s.memory_size == 0       # entry consumed


def test_stitcher_rejects_far_new_track():
    kf = IMMFilter()
    s = TrackletStitcher(imm_filter=kf, fps=30, memory_seconds=5.0,
                         max_mahalanobis=12.59)
    removed = _make_track(kf, 1, cx=500, cy=300, vx=6.0, vy=0.0, frame_id=100)
    s.remember([removed], frame_id=100)
    new = _make_track(kf, 99, cx=1500, cy=300, vx=6.0, vy=0.0,
                      frame_id=110)
    new.start_frame = 110
    n = s.maybe_stitch([new], frame_id=110)
    assert n == 0
    assert new.track_id == 99       # untouched


def test_memory_expires_after_window():
    kf = IMMFilter()
    s = TrackletStitcher(imm_filter=kf, fps=30, memory_seconds=2.0,
                         max_mahalanobis=50.0)
    removed = _make_track(kf, 1, cx=500, cy=300, vx=0.0, vy=0.0, frame_id=100)
    s.remember([removed], frame_id=100)
    # 5 seconds (150 frames) later -> entry should be trimmed away.
    new = _make_track(kf, 99, cx=500, cy=300, vx=0.0, vy=0.0, frame_id=250)
    new.start_frame = 250
    n = s.maybe_stitch([new], frame_id=250)
    assert n == 0
    assert s.memory_size == 0


def test_no_stitch_when_no_memory():
    kf = IMMFilter()
    s = TrackletStitcher(imm_filter=kf, fps=30)
    new = _make_track(kf, 99, cx=500, cy=300, vx=0.0, vy=0.0, frame_id=10)
    new.start_frame = 10
    assert s.maybe_stitch([new], frame_id=10) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
