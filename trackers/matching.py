"""Slim association/matching helpers, vendored from BoT-SORT.

Differences vs upstream:
    * IoU computed in pure numpy (no cython_bbox / cython compile step).
    * chi2inv95 imported from imm_filter (so swapping the filter doesn't
      require touching this module).
    * np.float deprecation fixed (use plain float).
    * lap.lapjv is wrapped with a scipy fallback if `lap` isn't installed.
"""

from __future__ import annotations

import numpy as np
import scipy
from scipy.spatial.distance import cdist

from . import imm_filter


# ----------------------------------------------------------------------
# Linear assignment
# ----------------------------------------------------------------------
def _lapjv_or_scipy(cost_matrix: np.ndarray, thresh: float):
    """Hungarian / Jonker-Volgenant assignment with a graceful scipy fallback.

    Returns (matches, unmatched_a, unmatched_b) where matches is an Nx2
    array of (row_index, col_index) and the unmatched arrays are 1-D
    arrays of indices.
    """
    try:
        import lap  # type: ignore
        cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
        matches = [[ix, mx] for ix, mx in enumerate(x) if mx >= 0]
        unmatched_a = np.where(x < 0)[0]
        unmatched_b = np.where(y < 0)[0]
        matches = np.asarray(matches)
        return matches, unmatched_a, unmatched_b
    except ImportError:
        from scipy.optimize import linear_sum_assignment

        cm = cost_matrix.copy()
        # Forbid above-threshold pairs by setting them very high.
        cm[cm > thresh] = thresh + 1e6
        rows, cols = linear_sum_assignment(cm)
        matches = []
        for r, c in zip(rows, cols):
            if cost_matrix[r, c] <= thresh:
                matches.append([r, c])
        matches = np.asarray(matches)
        matched_rows = set(matches[:, 0].tolist()) if len(matches) else set()
        matched_cols = set(matches[:, 1].tolist()) if len(matches) else set()
        unmatched_a = np.array(
            [i for i in range(cost_matrix.shape[0]) if i not in matched_rows]
        )
        unmatched_b = np.array(
            [j for j in range(cost_matrix.shape[1]) if j not in matched_cols]
        )
        return matches, unmatched_a, unmatched_b


def linear_assignment(cost_matrix: np.ndarray, thresh: float):
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            tuple(range(cost_matrix.shape[0])),
            tuple(range(cost_matrix.shape[1])),
        )
    return _lapjv_or_scipy(cost_matrix, thresh)


# ----------------------------------------------------------------------
# IoU (numpy)
# ----------------------------------------------------------------------
def _bbox_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU between two sets of TLBR boxes. Pure numpy.

    boxes_a: (N, 4) tlbr
    boxes_b: (M, 4) tlbr
    returns: (N, M)
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=float)

    a = np.asarray(boxes_a, dtype=float)
    b = np.asarray(boxes_b, dtype=float)

    area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, a_min=0.0, a_max=None)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter + 1e-7
    return inter / union


def ious(atlbrs, btlbrs):
    return _bbox_iou(np.asarray(atlbrs, dtype=float),
                     np.asarray(btlbrs, dtype=float))


def iou_distance(atracks, btracks):
    """1 - IoU cost matrix between track lists (or pre-computed tlbr arrays)."""
    if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (
        len(btracks) > 0 and isinstance(btracks[0], np.ndarray)
    ):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [t.tlbr for t in atracks]
        btlbrs = [t.tlbr for t in btracks]
    return 1.0 - ious(atlbrs, btlbrs)


def v_iou_distance(atracks, btracks):
    if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (
        len(btracks) > 0 and isinstance(btracks[0], np.ndarray)
    ):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [t.tlwh_to_tlbr(t.pred_bbox) for t in atracks]
        btlbrs = [t.tlwh_to_tlbr(t.pred_bbox) for t in btracks]
    return 1.0 - ious(atlbrs, btlbrs)


# ----------------------------------------------------------------------
# Re-ID / motion fusion (kept for API parity; ReID is unused by default)
# ----------------------------------------------------------------------
def embedding_distance(tracks, detections, metric="cosine"):
    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=float)
    if cost_matrix.size == 0:
        return cost_matrix
    det_features = np.asarray([t.curr_feat for t in detections], dtype=float)
    track_features = np.asarray([t.smooth_feat for t in tracks], dtype=float)
    cost_matrix = np.maximum(0.0, cdist(track_features, det_features, metric))
    return cost_matrix


def gate_cost_matrix(kf, cost_matrix, tracks, detections, only_position=False):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = imm_filter.chi2inv95[gating_dim]
    measurements = np.asarray([det.to_xywh() for det in detections])
    for row, track in enumerate(tracks):
        gd = kf.gating_distance(track.mean, track.covariance,
                                measurements, only_position)
        cost_matrix[row, gd > gating_threshold] = np.inf
    return cost_matrix


def fuse_motion(kf, cost_matrix, tracks, detections, only_position=False,
                lambda_=0.98):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = imm_filter.chi2inv95[gating_dim]
    measurements = np.asarray([det.to_xywh() for det in detections])
    for row, track in enumerate(tracks):
        gd = kf.gating_distance(track.mean, track.covariance,
                                measurements, only_position, metric="maha")
        cost_matrix[row, gd > gating_threshold] = np.inf
        cost_matrix[row] = lambda_ * cost_matrix[row] + (1 - lambda_) * gd
    return cost_matrix


def fuse_iou(cost_matrix, tracks, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    reid_sim = 1 - cost_matrix
    iou_dist = iou_distance(tracks, detections)
    iou_sim = 1 - iou_dist
    fuse_sim = reid_sim * (1 + iou_sim) / 2
    return 1 - fuse_sim


def fuse_score(cost_matrix, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([d.score for d in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_sim = iou_sim * det_scores
    return 1 - fuse_sim
