"""Correctness tests for Weighted Box Fusion + EnsembleDetector.

These are the most safety-critical tests in the project: WBF silently
producing wrong-shape boxes or wrong scores would degrade detection
accuracy without any visible error. Each property below corresponds to
a specific failure mode.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.ensemble import (
    EnsembleDetector,
    _box_iou,
    weighted_box_fusion,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _box(x, y, w, h, score=0.9, cls=0):
    return np.array([[x, y, x + w, y + h, score, cls]], dtype=float)


# ---------------------------------------------------------------------------
# 1. IoU primitive
# ---------------------------------------------------------------------------
def test_box_iou_identical_is_one():
    b = np.array([10, 10, 30, 30])
    assert abs(_box_iou(b, b) - 1.0) < 1e-9


def test_box_iou_disjoint_is_zero():
    a = np.array([0, 0, 10, 10])
    b = np.array([100, 100, 110, 110])
    assert _box_iou(a, b) == 0.0


def test_box_iou_half_overlap():
    # 100x100 box and another shifted by 50 in x: intersection 50x100=5000,
    # union 100*100 + 100*100 - 5000 = 15000. IoU = 1/3.
    a = np.array([0, 0, 100, 100])
    b = np.array([50, 0, 150, 100])
    assert abs(_box_iou(a, b) - (1.0 / 3.0)) < 1e-6


# ---------------------------------------------------------------------------
# 2. WBF: same-place agreement averages boxes and gets full consensus score
# ---------------------------------------------------------------------------
def test_wbf_two_models_same_box_full_consensus():
    d1 = _box(100, 100, 30, 30, score=0.8)
    d2 = _box(102, 102, 30, 30, score=0.6)   # ~93% IoU with d1
    out = weighted_box_fusion([(d1, 1.0), (d2, 1.0)], iou_thresh=0.5)
    assert len(out) == 1
    # Score-weighted box average: cluster's running avg uses *weighted*
    # update, so the higher-score box dominates slightly.
    expected_x1 = (100 * 0.8 + 102 * 0.6) / (0.8 + 0.6)
    assert abs(out[0, 0] - expected_x1) < 1e-3
    # Full consensus -> score is mean of members (0.7), no penalty.
    assert abs(out[0, 4] - 0.7) < 1e-6


def test_wbf_only_one_model_sees_box_gets_consensus_penalty():
    d1 = _box(100, 100, 30, 30, score=0.9)
    out = weighted_box_fusion([(d1, 1.0), (np.zeros((0, 6)), 1.0)],
                              iou_thresh=0.5)
    assert len(out) == 1
    # Single supporter out of 2 models -> score halved.
    assert abs(out[0, 4] - 0.45) < 1e-6


def test_wbf_disjoint_boxes_kept_separate():
    d1 = _box(100, 100, 30, 30, score=0.9)
    d2 = _box(500, 500, 30, 30, score=0.7)
    out = weighted_box_fusion([(d1, 1.0), (d2, 1.0)], iou_thresh=0.5)
    assert len(out) == 2
    xs = sorted(out[:, 0])
    assert xs[0] == 100 and xs[1] == 500


# ---------------------------------------------------------------------------
# 3. WBF: class-aware (different classes don't merge)
# ---------------------------------------------------------------------------
def test_wbf_does_not_merge_different_classes():
    d1 = _box(100, 100, 30, 30, score=0.9, cls=0)
    d2 = _box(100, 100, 30, 30, score=0.9, cls=1)
    out = weighted_box_fusion([(d1, 1.0), (d2, 1.0)], iou_thresh=0.5)
    assert len(out) == 2
    classes = sorted(out[:, 5])
    assert classes == [0.0, 1.0]


# ---------------------------------------------------------------------------
# 4. WBF: weighted sources amplify the trusted source
# ---------------------------------------------------------------------------
def test_wbf_higher_weight_pulls_box_toward_trusted_source():
    d_trusted = _box(100, 100, 30, 30, score=0.5)
    d_other = _box(120, 100, 30, 30, score=0.5)
    out = weighted_box_fusion(
        [(d_trusted, 5.0), (d_other, 1.0)],
        iou_thresh=0.15,    # 20 px shift on 30x30 box -> IoU ~= 0.2
    )
    assert len(out) == 1
    # Effective scores: 2.5 vs 0.5 -> avg should land near x1=103
    expected_x1 = (100 * 2.5 + 120 * 0.5) / (2.5 + 0.5)   # = 103.33
    assert abs(out[0, 0] - expected_x1) < 0.5


# ---------------------------------------------------------------------------
# 5. WBF: empty input -> empty output (and no exceptions)
# ---------------------------------------------------------------------------
def test_wbf_empty_input_returns_empty():
    out = weighted_box_fusion([(np.zeros((0, 6)), 1.0),
                               (np.zeros((0, 6)), 1.0)])
    assert out.shape == (0, 6)


def test_wbf_handles_no_sources_gracefully():
    out = weighted_box_fusion([])
    assert out.shape == (0, 6)


# ---------------------------------------------------------------------------
# 6. WBF: skip_box_thresh prunes low-score input before fusion
# ---------------------------------------------------------------------------
def test_wbf_skip_box_thresh_drops_weak_inputs():
    d1 = _box(100, 100, 30, 30, score=0.9)
    d2 = _box(100, 100, 30, 30, score=0.05)   # weak, should be dropped
    out = weighted_box_fusion([(d1, 1.0), (d2, 1.0)], skip_box_thresh=0.10,
                              iou_thresh=0.5)
    assert len(out) == 1
    # Only 1 of 2 models effectively contributed -> consensus penalty halves.
    assert abs(out[0, 4] - 0.45) < 1e-6


# ---------------------------------------------------------------------------
# 7. WBF: 5-of-7-agreement scenario (exactly the tier-1 multi-scale use case)
# ---------------------------------------------------------------------------
def test_wbf_partial_consensus_score_proportional_to_supporters():
    box = lambda s: _box(100, 100, 30, 30, score=s)
    out = weighted_box_fusion(
        [(box(0.9), 1.0)] * 5 + [(np.zeros((0, 6)), 1.0)] * 2,
        iou_thresh=0.5,
    )
    assert len(out) == 1
    # 5 supporters / 7 models, all members same score 0.9 -> avg=0.9
    # final score = 0.9 * 5/7 ~= 0.6428
    assert abs(out[0, 4] - 0.9 * 5 / 7) < 1e-4


# ---------------------------------------------------------------------------
# 8. WBF: conf_type="max" returns the max member score (capped by consensus)
# ---------------------------------------------------------------------------
def test_wbf_conf_type_max_uses_max_score():
    d1 = _box(100, 100, 30, 30, score=0.9)
    d2 = _box(100, 100, 30, 30, score=0.3)
    out = weighted_box_fusion([(d1, 1.0), (d2, 1.0)],
                              iou_thresh=0.5, conf_type="max")
    assert len(out) == 1
    # max=0.9, full consensus -> 0.9
    assert abs(out[0, 4] - 0.9) < 1e-6


# ---------------------------------------------------------------------------
# 9. EnsembleDetector: contracts on call counts and pass count
# ---------------------------------------------------------------------------
class _RecYolo:
    """Stub: returns one center-box per crop, records each call's imgsz."""

    def __init__(self, det_box=(300, 300, 30, 30)):
        self.calls: list[tuple[int, int, int]] = []
        self.box = det_box

    def __call__(self, frame, conf=None, imgsz=None):
        h, w = frame.shape[:2]
        self.calls.append((h, w, imgsz or 0))
        x, y, bw, bh = self.box
        return np.array([[x, y, x + bw, y + bh, 0.8, 0]], dtype=float)


def test_ensemble_runs_one_pass_per_scale():
    y = _RecYolo()
    e = EnsembleDetector(y, scales=(640, 1024), tta_hflip=False)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    e(frame)
    assert e.num_passes == 2
    assert len(y.calls) == 2
    sizes = sorted(c[2] for c in y.calls)
    assert sizes == [640, 1024]


def test_ensemble_tta_doubles_passes():
    y = _RecYolo()
    e = EnsembleDetector(y, scales=(640, 1024), tta_hflip=True)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    e(frame)
    assert e.num_passes == 4
    assert len(y.calls) == 4


# ---------------------------------------------------------------------------
# 10. EnsembleDetector: TTA hflip produces correctly *unflipped* coords
# ---------------------------------------------------------------------------
def test_ensemble_hflip_unflips_x_coords_correctly():
    """A detector that always returns a box at x in [10,40] in its INPUT
    frame should yield, after hflip-then-unflip, a box at x in [W-40, W-10]."""
    W = 1920

    class _LeftBoxDet:
        def __call__(self, frame, conf=None, imgsz=None):
            return np.array([[10, 10, 40, 40, 0.9, 0]], dtype=float)

    e = EnsembleDetector(_LeftBoxDet(), scales=(640,), tta_hflip=True,
                         iou_thresh=0.0001)   # any positive overlap clusters
    out = e(np.zeros((1080, W, 3), dtype=np.uint8))
    # We get TWO clusters: one at x=10 (orig pass) and one at x=W-40
    # (the unflipped flipped pass). They're disjoint -> both survive.
    xs = sorted(out[:, 0])
    assert abs(xs[0] - 10) < 1e-6
    assert abs(xs[1] - (W - 40)) < 1e-6


# ---------------------------------------------------------------------------
# 11. EnsembleDetector: when the same box is detected at every scale
#     -> exactly one fused output, full-consensus score.
# ---------------------------------------------------------------------------
def test_ensemble_full_consensus_yields_single_box_unpenalized():
    y = _RecYolo(det_box=(300, 300, 50, 50))
    e = EnsembleDetector(y, scales=(640, 800, 1024), tta_hflip=False,
                         iou_thresh=0.5)
    out = e(np.zeros((1080, 1920, 3), dtype=np.uint8))
    assert len(out) == 1
    # All 3 passes returned the same box at (300,300,350,350) -> avg=0.8
    # Full consensus -> 0.8 * 3/3 = 0.8.
    assert abs(out[0, 4] - 0.8) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
