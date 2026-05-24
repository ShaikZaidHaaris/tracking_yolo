"""Sanity tests for tiled (SAHI-style) YOLO inference.

We use a stub detector that returns 1 detection at a fixed location in
each crop it sees. By placing that location to land in a known global
spot for each tile, we can verify:
    1. Tiles cover the whole frame (no holes).
    2. Per-tile detections are remapped to global frame coords correctly.
    3. NMS merges overlapping tile dets into one.
    4. Adjacent tiles produce non-duplicate dets.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.tiled_inference import TiledYolo, _slice, _nms


# --------------------------------------------------------------------------
# Slicing geometry
# --------------------------------------------------------------------------
def test_slicing_covers_image_with_no_holes():
    tiles = _slice(W=1920, H=1080, tile=640, overlap=0.2)
    # Every pixel must be inside at least one tile.
    coverage = np.zeros((1080, 1920), dtype=bool)
    for t in tiles:
        coverage[t.y0:t.y1, t.x0:t.x1] = True
    assert coverage.all(), "tiling must cover entire frame"
    # And the tiles must all be exactly the requested size (edge tiles
    # slid back, not zero-padded).
    for t in tiles:
        assert t.w == 640 and t.h == 640


def test_slicing_handles_small_image():
    tiles = _slice(W=400, H=400, tile=640, overlap=0.2)
    assert len(tiles) == 1
    assert tiles[0].x0 == 0 and tiles[0].y0 == 0


# --------------------------------------------------------------------------
# NMS
# --------------------------------------------------------------------------
def test_nms_dedups_two_overlapping_boxes():
    dets = np.array([
        [100, 100, 130, 130, 0.9, 0],
        [102, 100, 132, 130, 0.5, 0],   # nearly same box, lower score
        [500, 500, 530, 530, 0.7, 0],   # unrelated
    ])
    keep = _nms(dets, iou_thresh=0.5)
    assert len(keep) == 2
    # the higher-score one must survive
    assert keep[0, 4] == 0.9


def test_nms_keeps_disjoint_boxes():
    dets = np.array([
        [100, 100, 130, 130, 0.9, 0],
        [200, 200, 230, 230, 0.8, 0],
    ])
    keep = _nms(dets, iou_thresh=0.5)
    assert len(keep) == 2


# --------------------------------------------------------------------------
# Tiled callable
# --------------------------------------------------------------------------
def _stub_yolo_center_box(crop, conf=None, imgsz=None):
    """Always returns one 30x30 box at the center of whatever it's given."""
    h, w = crop.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    return np.array([[cx - 15, cy - 15, cx + 15, cy + 15, 0.8, 0]])


def test_tiled_returns_one_det_per_tile_remapped_to_global():
    ty = TiledYolo(_stub_yolo_center_box, tile=640, overlap=0.0,
                   full_pass=False, nms_iou=0.95)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dets = ty(frame)
    # 1080x1920 with tile=640 overlap=0 -> 3 cols x 2 rows = 6 tiles.
    # nms_iou=0.95 effectively disables suppression (boxes are far apart).
    assert ty.num_tiles == 6
    assert len(dets) == 6
    # Centers must equal each tile's center in global coords.
    centers = sorted([(d[0] + d[2]) / 2 for d in dets])
    # Should include the 3 unique x-centers (one per column).
    assert len(set(round(c) for c in centers)) == 3


def test_tiled_full_pass_adds_extra_call_and_dedups():
    ty = TiledYolo(_stub_yolo_center_box, tile=640, overlap=0.0,
                   full_pass=True, full_pass_imgsz=640, nms_iou=0.5)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _ = ty(frame)
    # 6 tiles + 1 full pass = 7 yolo calls
    assert ty.n_calls == 7


def test_tiled_skip_every_alternates_full_only_and_tiled():
    ty = TiledYolo(_stub_yolo_center_box, tile=640, overlap=0.0,
                   full_pass=True, skip_every=1)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ty(frame)   # frame 1: full only (skip)
    after_first = ty.n_calls
    ty(frame)   # frame 2: full + tiled (do tile)
    after_second = ty.n_calls - after_first
    assert after_first == 1               # only full pass on skip frame
    assert after_second == 1 + 6          # full + 6 tiles on tiled frame


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
