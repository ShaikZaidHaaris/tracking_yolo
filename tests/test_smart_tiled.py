"""Tests for SmartTiledYolo gating logic.

We use a stub detector that records every crop it's called with so we
can assert exactly which tiles ran. This requires cv2 (the SmartTiled
implementation calls cv2.resize / cv2.cvtColor / cv2.absdiff to compute
the motion mask), so the tests are skipped if cv2 is unavailable.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cv2 = pytest.importorskip("cv2")

from trackers.tiled_inference import SmartTiledYolo


# ---------------------------------------------------------------------------
# Stub YOLO that records the calls it received
# ---------------------------------------------------------------------------
class _RecordingStub:
    """Returns one center-box per crop and remembers every call."""

    def __init__(self):
        self.calls: list[tuple[int, int, int, int]] = []   # (h, w, conf*1000, imgsz)

    def __call__(self, crop, conf=None, imgsz=None):
        h, w = crop.shape[:2]
        c = int((conf or 0.0) * 1000)
        self.calls.append((h, w, c, imgsz or 0))
        cx, cy = w / 2.0, h / 2.0
        return np.array([[cx - 15, cy - 15, cx + 15, cy + 15, 0.8, 0]])

    @property
    def n_full_calls(self) -> int:
        return sum(1 for (h, w, _, _) in self.calls if h >= 1000 or w >= 1000)

    @property
    def n_tile_calls(self) -> int:
        return sum(1 for (h, w, _, _) in self.calls if h < 1000 and w < 1000)


# ---------------------------------------------------------------------------
# 1. First frame: motion mask is None -> all tiles must run (cold start)
# ---------------------------------------------------------------------------
def test_first_frame_runs_every_tile():
    stub = _RecordingStub()
    ty = SmartTiledYolo(stub, tile=640, overlap=0.0,
                        full_pass=True, refresh_every=10, nms_iou=0.95)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _ = ty(frame)
    # 6 tiles + 1 full pass on the very first frame (no prior to gate).
    assert stub.n_full_calls == 1
    assert stub.n_tile_calls == 6
    assert ty.n_tiles_run == 6
    assert ty.n_tiles_skipped == 0


def test_first_frame_skips_tiles_when_cold_start_disabled():
    stub = _RecordingStub()
    ty = SmartTiledYolo(
        stub, tile=640, overlap=0.0, full_pass=True, refresh_every=10,
        nms_iou=0.95, cold_start_all_tiles=False,
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _ = ty(frame)
    assert stub.n_full_calls == 1
    assert stub.n_tile_calls == 0
    assert ty.n_tiles_run == 0
    assert ty.n_tiles_skipped == 6


# ---------------------------------------------------------------------------
# 2. Static identical frames -> no motion -> all tiles skipped
#    (until the periodic refresh kicks in)
# ---------------------------------------------------------------------------
def test_static_frames_skip_tiles_then_periodic_refresh():
    stub = _RecordingStub()
    ty = SmartTiledYolo(stub, tile=640, overlap=0.0,
                        full_pass=True, refresh_every=5, nms_iou=0.95,
                        motion_thresh=10)
    # All-zero frame, repeated. After first frame, motion mask is all False.
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ty(frame)   # frame 1: cold start, runs all 6 tiles + full
    n_after_1 = stub.n_tile_calls
    assert n_after_1 == 6

    # Frames 2, 3, 4, 5: zero motion. Tiles get skipped until periodic.
    for _ in range(4):
        ty(frame)

    # Up to and including frame 5: tiles should still all be skipped
    # (refresh_every=5 means each tile fires when its counter HITS 5).
    # frame 1 ran each tile; counter resets to 0 at run.
    # frames 2,3,4,5 increment counter to 1,2,3,4 -> still no fire.
    assert stub.n_tile_calls == 6, "no extra tiles should have run yet"

    # Frame 6: counter for each tile reaches 5 -> periodic refresh fires.
    ty(frame)
    assert stub.n_tile_calls == 12, "all 6 tiles should periodic-refresh on frame 6"


# ---------------------------------------------------------------------------
# 3. Motion in only ONE tile -> only that tile runs (others skipped)
# ---------------------------------------------------------------------------
def test_motion_only_runs_motion_tiles():
    stub = _RecordingStub()
    ty = SmartTiledYolo(stub, tile=640, overlap=0.0,
                        full_pass=False, refresh_every=10000,
                        motion_thresh=10, nms_iou=0.95)
    # Frame 1: cold start (runs all 6 tiles to seed _prev_gray).
    f1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ty(f1)
    n_after_seed = stub.n_tile_calls
    assert n_after_seed == 6

    # Frame 2: change pixels only inside tile (col=2, row=1) i.e. roughly
    # x in [1280, 1920) and y in [440, 1080). Put a bright square deep
    # inside that tile so the absdiff mask covers it after downscaling.
    f2 = f1.copy()
    f2[700:780, 1500:1580, :] = 255
    ty(f2)
    n_motion = stub.n_tile_calls - n_after_seed
    assert n_motion == 1, f"only the tile containing motion should run, got {n_motion}"


# ---------------------------------------------------------------------------
# 4. Track prior MUST-runs its tile even when the frame is fully static
# ---------------------------------------------------------------------------
def test_track_prior_forces_tile_even_without_motion():
    stub = _RecordingStub()
    ty = SmartTiledYolo(stub, tile=640, overlap=0.0,
                        full_pass=False, refresh_every=10000,
                        motion_thresh=10, nms_iou=0.95)
    f = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ty(f)                                         # frame 1: cold start, all tiles run
    seed = stub.n_tile_calls
    assert seed == 6

    # Mark a track at (x=1500, y=700) -> must-run the (col=2, row=1) tile.
    ty.set_track_priors([(1500, 700)])
    ty(f)                                         # frame 2: zero motion
    n_after_prior = stub.n_tile_calls - seed
    assert n_after_prior == 1, "track prior must force exactly its tile to run"


# ---------------------------------------------------------------------------
# 5. Diagnostics counters are coherent
# ---------------------------------------------------------------------------
def test_counters_total_to_num_tiles_per_frame():
    stub = _RecordingStub()
    ty = SmartTiledYolo(stub, tile=640, overlap=0.0,
                        full_pass=False, refresh_every=10000,
                        motion_thresh=10, nms_iou=0.95)
    f = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(5):
        ty(f)
    # 6 tiles per frame * 5 frames = 30 tile-decisions.
    assert ty.n_tiles_run + ty.n_tiles_skipped == 6 * 5


# ---------------------------------------------------------------------------
# 6. Full pass always fires regardless of gating
# ---------------------------------------------------------------------------
def test_full_pass_runs_every_frame_even_with_no_motion():
    stub = _RecordingStub()
    ty = SmartTiledYolo(stub, tile=640, overlap=0.0,
                        full_pass=True, refresh_every=10000,
                        motion_thresh=10, nms_iou=0.95)
    f = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(5):
        ty(f)
    assert stub.n_full_calls == 5


# ---------------------------------------------------------------------------
# 7. Detections from must-run tiles are correctly returned (not gated to /dev/null)
# ---------------------------------------------------------------------------
def test_detections_from_track_prior_tile_are_returned():
    stub = _RecordingStub()
    ty = SmartTiledYolo(stub, tile=640, overlap=0.0,
                        full_pass=False, refresh_every=10000,
                        motion_thresh=10, nms_iou=0.95)
    f = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ty(f)                                  # cold start
    ty.set_track_priors([(1500, 700)])
    dets = ty(f)                           # zero motion, but track prior forces tile
    # The stub returns 1 det at the center of every crop it sees;
    # exactly one tile fires this frame -> exactly 1 detection back.
    assert len(dets) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
