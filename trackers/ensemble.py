"""Multi-scale + TTA detector ensemble with Weighted Box Fusion.

Why this matters
----------------
A single YOLO call at one resolution sees the world through one fixed lens.
A 30 px drone at imgsz=640 becomes ~12 px in the model's input — right at
the small-object floor. Run the same model at imgsz=1024 and that drone
becomes ~19 px — clearly visible. Run with horizontal flip (TTA) and you
catch direction-of-motion biases the model picked up during training.

Combining the predictions is a real problem: vanilla NMS picks one
detection and throws away the others. That loses the information from
the "voters" — if 3 of 4 model-views see a drone in the same place but
the 4th doesn't, the score should reflect 3-out-of-4 consensus, not just
the single highest-confidence box.

**Weighted Box Fusion (Solovyev 2019, arXiv:1910.13302)** solves this:
boxes that mutually overlap are *averaged* (weighted by score), and the
final score reflects how many independent views agreed. Empirically WBF
beats NMS by 1-3 mAP on multi-source ensembles; it's the de-facto
standard in Kaggle detection competitions for that reason.

Cost: ~K-fold inference (K = number of (scale, flip) variants). On a
4090 with YOLO26-s at imgsz=640: ~2.5 ms × 4 variants = ~10 ms total per
frame for the ensemble pass. Still real-time at 100+ fps.

Composes with the rest of the pipeline:
    yolo_source = YoloSource(weights, ...)
    det_source = EnsembleDetector(yolo_source,
                                  scales=(640, 1024),
                                  tta_hflip=True)
    det_source = SmartTiledYolo(det_source, ...)   # optional
    tracker = BoTSORT(...)
The tracker is unchanged.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Weighted Box Fusion primitive
# ---------------------------------------------------------------------------
def _box_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    """IoU between two [x1,y1,x2,y2] arrays in any consistent units."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter + 1e-9
    return inter / union


def weighted_box_fusion(
    predictions: Iterable[tuple[np.ndarray, float]],
    iou_thresh: float = 0.55,
    skip_box_thresh: float = 0.0,
    conf_type: str = "avg",
    n_models: int | None = None,
) -> np.ndarray:
    """Merge detections from K independent sources via WBF.

    Algorithm (faithful to Solovyev 2019):
      1. Concatenate all source detections, multiply each box's score by
         its source weight, then sort all detections by descending score.
      2. Walk the list. For each detection, find the cluster (same class)
         whose running average box has IoU >= `iou_thresh`. If found,
         add this box to the cluster and update the cluster's running
         box as a score-weighted mean of all member boxes; also accumulate
         scores. Otherwise start a new cluster of size 1.
      3. For each final cluster:
           - The output box is the score-weighted mean of member boxes
             (already maintained).
           - The output score is `avg_member_score * min(1, T / n_models)`
             where T = number of members. This rewards consensus and
             penalises boxes seen by only one model.

    Parameters
    ----------
    predictions : iterable of (dets, weight)
        Each `dets` is (N, 6) [x1,y1,x2,y2,score,cls]. `weight` is a
        per-source multiplier on the score (default 1.0 each).
    iou_thresh : float
        IoU above which two boxes are considered the same object. 0.55
        is a good default; lower (0.45) for tiny objects (small IoU
        misalignment), higher (0.65) for larger objects.
    skip_box_thresh : float
        Drop input boxes with score < this BEFORE fusion. 0.0 disables.
    conf_type : {"avg", "max"}
        How to compute final score from cluster members. "avg" is the
        Solovyev paper; "max" is closer to NMS (less recall on small
        objects). Default "avg".
    n_models : int or None
        Used for the consensus-penalty term. If None, set to number of
        sources passed in. (Pass an explicit larger number if you only
        passed a subset of expected sources this frame, e.g. dropped
        ones that returned no boxes.)

    Returns
    -------
    np.ndarray of shape (M, 6)
        Fused detections in the same coordinate space as inputs.
    """
    src_list = list(predictions)
    if n_models is None:
        n_models = len(src_list)
    if n_models <= 0:
        return np.zeros((0, 6), dtype=float)

    rows: list[np.ndarray] = []
    weights: list[float] = []
    for dets, w in src_list:
        if dets is None or len(dets) == 0:
            continue
        if dets.shape[1] == 5:
            dets = np.concatenate([dets, np.zeros((len(dets), 1))], axis=1)
        dets = np.asarray(dets, dtype=float).copy()
        dets[:, 4] *= float(w)
        if skip_box_thresh > 0:
            dets = dets[dets[:, 4] >= skip_box_thresh]
        if len(dets):
            rows.append(dets)
            weights.append(float(w))

    if not rows:
        return np.zeros((0, 6), dtype=float)

    all_dets = np.concatenate(rows, axis=0)
    order = np.argsort(-all_dets[:, 4])
    all_dets = all_dets[order]

    # cluster: dict with running box, sum of weighted scores, member scores,
    # member boxes, class label.
    clusters: list[dict] = []

    for det in all_dets:
        x1, y1, x2, y2, s, c = det
        box = np.array([x1, y1, x2, y2], dtype=float)

        best_iou = iou_thresh
        best_idx = -1
        for j, cl in enumerate(clusters):
            if cl["cls"] != c:
                continue
            ov = _box_iou(box, cl["box"])
            if ov > best_iou:
                best_iou = ov
                best_idx = j

        if best_idx >= 0:
            cl = clusters[best_idx]
            cl["scores"].append(s)
            cl["boxes"].append(box)
            # update score-weighted average box
            scores_arr = np.asarray(cl["scores"])
            boxes_arr = np.asarray(cl["boxes"])
            cl["box"] = (boxes_arr * scores_arr[:, None]).sum(axis=0) / scores_arr.sum()
        else:
            clusters.append({
                "box": box.copy(),
                "boxes": [box],
                "scores": [s],
                "cls": c,
            })

    out = np.zeros((len(clusters), 6), dtype=float)
    for i, cl in enumerate(clusters):
        n = len(cl["scores"])
        scores_arr = np.asarray(cl["scores"])
        if conf_type == "max":
            final_score = scores_arr.max()
        else:
            final_score = scores_arr.mean()
        # consensus penalty: a single-model detection gets 1/n_models of
        # the score it would get if all models agreed.
        final_score *= min(1.0, n / max(1, n_models))
        out[i, :4] = cl["box"]
        out[i, 4] = final_score
        out[i, 5] = cl["cls"]

    # Re-sort by final score (high first) to match NMS convention.
    out = out[np.argsort(-out[:, 4])]
    return out


# ---------------------------------------------------------------------------
# EnsembleDetector
# ---------------------------------------------------------------------------
class EnsembleDetector:
    """Wraps any YoloSource-like callable; runs it at multiple scales (and
    optionally horizontally-flipped) and fuses results with WBF.

    Drop-in replacement: same `(frame, conf=, imgsz=) -> (N, 6)` interface.

    Parameters
    ----------
    yolo : callable
        Underlying single-shot detector (e.g. YoloSource).
    scales : tuple of int
        imgsz values to run at. The full ensemble is `scales x (1 + tta_hflip)`
        forward passes. Defaults to (640,) — i.e. no extra scales — to be
        a no-op when used naively.
    tta_hflip : bool
        Also run a horizontally-flipped pass per scale.
    iou_thresh : float
        WBF clustering IoU.
    skip_box_thresh : float
        Drop boxes below this score before fusion (each source's own
        conf threshold still applies first).
    conf_type : {"avg", "max"}
        See `weighted_box_fusion`.
    weights : sequence of float or None
        Optional per-pass weights (same length as the actual pass count
        in scale-major, hflip-minor order). Defaults to all 1.0.
    """

    def __init__(
        self,
        yolo,
        scales: tuple[int, ...] = (640,),
        tta_hflip: bool = False,
        iou_thresh: float = 0.55,
        skip_box_thresh: float = 0.0,
        conf_type: str = "avg",
        weights: tuple[float, ...] | None = None,
    ) -> None:
        self.yolo = yolo
        self.scales = tuple(int(s) for s in scales)
        self.tta_hflip = bool(tta_hflip)
        self.iou_thresh = float(iou_thresh)
        self.skip_box_thresh = float(skip_box_thresh)
        self.conf_type = conf_type

        n_passes = len(self.scales) * (2 if self.tta_hflip else 1)
        if weights is None:
            self.weights = tuple(1.0 for _ in range(n_passes))
        else:
            assert len(weights) == n_passes, \
                f"weights len {len(weights)} != n_passes {n_passes}"
            self.weights = tuple(float(w) for w in weights)

        self.n_calls = 0
        self.n_frames = 0

    @property
    def num_passes(self) -> int:
        return len(self.scales) * (2 if self.tta_hflip else 1)

    def __call__(self, frame: np.ndarray, conf=None, imgsz=None) -> np.ndarray:
        # imgsz arg is intentionally ignored; we fan out across self.scales.
        self.n_frames += 1
        H, W = frame.shape[:2]
        preds: list[tuple[np.ndarray, float]] = []

        flipped = None
        wi = 0
        for s in self.scales:
            self.n_calls += 1
            d = self.yolo(frame, conf=conf, imgsz=s)
            preds.append((d if d is not None else np.zeros((0, 6)), self.weights[wi]))
            wi += 1

            if self.tta_hflip:
                if flipped is None:
                    flipped = np.ascontiguousarray(frame[:, ::-1])
                self.n_calls += 1
                d_f = self.yolo(flipped, conf=conf, imgsz=s)
                if d_f is not None and len(d_f):
                    d_f = d_f.copy().astype(float)
                    if d_f.shape[1] == 5:
                        d_f = np.concatenate([d_f, np.zeros((len(d_f), 1))], axis=1)
                    # unflip x: x1' = W - x2; x2' = W - x1
                    new_x1 = W - d_f[:, 2]
                    new_x2 = W - d_f[:, 0]
                    d_f[:, 0] = new_x1
                    d_f[:, 2] = new_x2
                else:
                    d_f = np.zeros((0, 6))
                preds.append((d_f, self.weights[wi]))
                wi += 1

        return weighted_box_fusion(
            preds,
            iou_thresh=self.iou_thresh,
            skip_box_thresh=self.skip_box_thresh,
            conf_type=self.conf_type,
            n_models=self.num_passes,
        )

    # ------------------------------------------------------------------
    # Batched ensemble inference. If the underlying YOLO supports
    # ``predict_batch`` (single-scale, no tta), we forward to it once per
    # scale and fuse per crop with WBF. Otherwise we just loop. Returns a
    # list of (N, 6) arrays already shifted to global coords.
    # ------------------------------------------------------------------
    def predict_batch(
        self,
        items: list[tuple[np.ndarray, int, int]],
        conf=None,
        imgsz=None,
    ) -> list[np.ndarray]:
        if not items:
            return []
        # No fast path when we need hflip TTA — just loop.
        has_batch = hasattr(self.yolo, "predict_batch") and callable(self.yolo.predict_batch)
        if not has_batch or self.tta_hflip:
            return [self(crop)[:, :].astype(float) + 0 if False else self.__call__(crop)
                    if False else self._ensemble_single(crop, x0, y0, conf)
                    for crop, x0, y0 in items]

        # Per-scale batched calls; collect predictions per crop, fuse.
        # Each crop's local-coord predictions are stored, then we shift to
        # global coords *after* WBF (WBF is scale-invariant per crop).
        n = len(items)
        per_crop_preds: list[list[tuple[np.ndarray, float]]] = [[] for _ in range(n)]
        wi = 0
        for s in self.scales:
            self.n_calls += 1
            batched = self.yolo.predict_batch(
                [(crop, 0, 0) for crop, _, _ in items], conf=conf, imgsz=s,
            )
            w = self.weights[wi]
            for i, arr in enumerate(batched):
                per_crop_preds[i].append((arr, w))
            wi += 1
        self.n_frames += 1

        out: list[np.ndarray] = []
        for (crop, x0, y0), preds in zip(items, per_crop_preds):
            fused = weighted_box_fusion(
                preds,
                iou_thresh=self.iou_thresh,
                skip_box_thresh=self.skip_box_thresh,
                conf_type=self.conf_type,
                n_models=self.num_passes,
            )
            if len(fused):
                fused = fused.astype(float)
                fused[:, 0] += x0
                fused[:, 1] += y0
                fused[:, 2] += x0
                fused[:, 3] += y0
            out.append(fused)
        return out

    def _ensemble_single(self, crop, x0, y0, conf) -> np.ndarray:
        """Fallback single-crop ensemble call with global-coord shift."""
        arr = self.__call__(crop, conf=conf)
        if len(arr):
            arr = arr.astype(float)
            arr[:, 0] += x0
            arr[:, 1] += y0
            arr[:, 2] += x0
            arr[:, 3] += y0
        return arr
