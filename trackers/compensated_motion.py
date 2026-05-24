"""Motion detection with explicit compensation for camera ego-motion.

Upgrades for *noticeable motion only* (vs noisy ocean/sky):
  * Temporal vote fusion: motion must appear in M of the last K binary masks.
  * Hybrid threshold: max(percentile, MAD, absolute floor) — kills faint shimmer.
  * Optional spatial median on residual before threshold (salt-and-pepper).
  * Contour filters: min side, max aspect ratio, min solidity / extent.

See `run_motion_detect.py` for CLI.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from trackers.ego_motion import EgoMotionStats, RobustAffineEgoMotion, RobustEgoMotionConfig


@dataclass
class CompensatedMotionConfig:
    gaussian_blur_sigma: float = 1.2
    gradient_weight: float = 0.28
    """Lower = less sensitivity to texture shimmer (waves); 0 = intensity only."""

    threshold_mode: str = "hybrid"
    """`hybrid` (recommended), `percentile`, or `mad`."""
    diff_percentile: float = 97.5
    mad_scale: float = 6.0
    min_abs_threshold: float = 14.0
    """Residual grey-level floor after fusion [0..255]; rejects faint compensation noise."""

    residual_median_ksize: int = 5
    """Odd spatial median on fused residual; 1 = off. Kills single-pixel sparkle."""

    morph_open: int = 5
    morph_close: int = 9
    min_contour_area: float = 900.0
    max_boxes: int = 32
    box_margin: float = 0.08
    ignore_border_frac: float = 0.03

    # Temporal persistence (main anti-noise lever)
    temporal_frames: int = 5
    """Rolling window length K for vote fusion."""
    temporal_votes_needed: int = 3
    """Binary pixel must be active in at least this many of the last K frames."""
    temporal_primed_only: bool = True
    """If True, suppress boxes until K frames of history exist (clean startup)."""

    # Blob shape filters (reject thin spray / edge fragments)
    min_bbox_side_px: int = 14
    max_aspect_ratio: float = 8.0
    min_solidity: float = 0.12
    """area / convex_hull_area; low = hair-like contour."""
    min_extent: float = 0.06
    """contour_area / (w*h); rejects sparse scribbles."""

    min_mean_fused_in_contour: float = 0.0
    """If > 0, reject blobs whose mean fused residual inside the contour is below
    this (0–255). Typical strict values: 18–28. 0 = disabled."""

    # Alignment (fixes “whole frame green” when affine similarity is wrong)
    ego_geometry: str = "homography"
    """`homography` = 8-DOF planar warp (recommended for sky/sea/handheld).
    `affine` = similarity-only (legacy; faster, worse alignment)."""
    photometric_match: bool = True
    """Linear gain/offset warped←curr per frame (removes exposure mismatch after warp)."""


class CameraCompensatedMotionDetector:
    """Stateful detector; call `process(frame_bgr)` once per frame."""

    def __init__(
        self,
        ego: RobustAffineEgoMotion | None = None,
        cfg: CompensatedMotionConfig | None = None,
    ) -> None:
        self.cfg = cfg or CompensatedMotionConfig()
        if ego is not None:
            self.ego = ego
        else:
            ecfg = replace(
                RobustEgoMotionConfig(),
                geometry=self.cfg.ego_geometry,
            )
            self.ego = RobustAffineEgoMotion(ecfg)
        self._prev_gray: np.ndarray | None = None
        self._prev_blur: np.ndarray | None = None
        self._mask_history: deque[np.ndarray] = deque(
            maxlen=max(1, self.cfg.temporal_frames)
        )
        self._shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self.ego.reset()
        self._prev_gray = self._prev_blur = None
        self._mask_history.clear()
        self._shape = None

    @staticmethod
    def _grad_mag(gray_u8: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)

    @staticmethod
    def _photometric_align_luma(warped_u8: np.ndarray, curr_u8: np.ndarray) -> np.ndarray:
        """Least-squares scale+offset so warped ≫ curr mean intensity (reduces global green)."""
        a = warped_u8.astype(np.float64).ravel()
        b = curr_u8.astype(np.float64).ravel()
        A = np.stack([a, np.ones_like(a)], axis=1)
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        alpha, beta = float(sol[0]), float(sol[1])
        alpha = float(np.clip(alpha, 0.35, 2.8))
        beta = float(np.clip(beta, -55.0, 55.0))
        return np.clip(alpha * warped_u8.astype(np.float64) + beta, 0, 255).astype(np.uint8)

    @staticmethod
    def _maybe_blur(gray: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0:
            return gray
        k = max(3, int(round(sigma * 6)) | 1)
        return cv2.GaussianBlur(gray, (k, k), sigma)

    def _threshold_residual(self, residual: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        r = residual.astype(np.float32).ravel()
        thr_pct = float(np.percentile(r, cfg.diff_percentile))
        med = float(np.median(r))
        mad = float(np.median(np.abs(r - med))) + 1e-6
        thr_mad = med + cfg.mad_scale * 1.4826 * mad

        if cfg.threshold_mode == "percentile":
            thr = thr_pct
        elif cfg.threshold_mode == "mad":
            thr = thr_mad
        else:
            # hybrid: strictest of percentile, MAD, and absolute floor
            thr = max(thr_pct, thr_mad, cfg.min_abs_threshold)
        mask = (residual >= thr).astype(np.uint8) * 255
        return mask

    @staticmethod
    def _median_blur_residual(residual: np.ndarray, k: int) -> np.ndarray:
        if k <= 1:
            return residual
        k = max(3, k | 1)
        # medianBlur expects uint8
        x = np.clip(residual, 0, 255).astype(np.uint8)
        return cv2.medianBlur(x, k).astype(np.float32)

    def _temporal_fuse(self, mask: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return (confirmed_mask, used_temporal)."""
        cfg = self.cfg
        self._mask_history.append(mask.astype(np.uint8).copy())
        K = max(1, cfg.temporal_frames)
        need = max(1, min(cfg.temporal_votes_needed, K))
        hist = list(self._mask_history)
        L = len(hist)

        if cfg.temporal_primed_only and L < K:
            return np.zeros_like(mask), True

        if L < K and not cfg.temporal_primed_only:
            need_eff = max(1, int(np.ceil(need * L / K)))
        else:
            need_eff = need

        stack = np.stack(hist, axis=0).astype(np.uint16)
        votes = stack.sum(axis=0)
        confirmed = (votes >= need_eff).astype(np.uint8) * 255
        return confirmed, True

    def _filter_contour_geometry(self, c: np.ndarray, fused: np.ndarray) -> bool:
        cfg = self.cfg
        area = cv2.contourArea(c)
        if area < cfg.min_contour_area:
            return False
        x, y, w, h = cv2.boundingRect(c)
        if w < 2 or h < 2:
            return False
        if min(w, h) < cfg.min_bbox_side_px:
            return False
        ar = max(w, h) / max(min(w, h), 1)
        if ar > cfg.max_aspect_ratio:
            return False
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull) + 1e-6
        solidity = area / hull_area
        if solidity < cfg.min_solidity:
            return False
        extent = area / (w * h + 1e-6)
        if extent < cfg.min_extent:
            return False
        if cfg.min_mean_fused_in_contour > 0:
            mm = np.zeros(fused.shape[:2], dtype=np.uint8)
            cv2.drawContours(mm, [c], 0, 255, thickness=-1)
            vals = fused[mm > 0]
            if vals.size == 0 or float(vals.mean()) < cfg.min_mean_fused_in_contour:
                return False
        return True

    def process(
        self,
        frame_bgr: np.ndarray,
        detections_tlbr: np.ndarray | None = None,
    ) -> dict:
        """Return dict with mask, diff, boxes_xyxy, H, ego_stats, contours."""
        cfg = self.cfg
        H0, W0 = frame_bgr.shape[:2]
        self._shape = (H0, W0)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        empty = {
            "mask": np.zeros((H0, W0), dtype=np.uint8),
            "mask_raw": np.zeros((H0, W0), dtype=np.uint8),
            "diff": np.zeros((H0, W0), dtype=np.float32),
            "boxes_xyxy": np.zeros((0, 4), dtype=np.float32),
            "contours": [],
            "H": np.eye(2, 3, dtype=np.float32),
            "ego_stats": EgoMotionStats(),
        }

        blur = self._maybe_blur(gray, cfg.gaussian_blur_sigma)

        if self._prev_gray is None:
            self._prev_gray = gray.copy()
            self._prev_blur = blur.copy()
            _, _ = self.ego.estimate(frame_bgr, detections_tlbr=detections_tlbr)
            return empty

        H_ego, st = self.ego.estimate(frame_bgr, detections_tlbr=detections_tlbr)

        H3 = getattr(self.ego, "_last_homography_3x3", None)
        if H3 is not None:
            warped_prev = cv2.warpPerspective(
                self._prev_blur,
                H3.astype(np.float32),
                (W0, H0),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        else:
            warped_prev = cv2.warpAffine(
                self._prev_blur,
                H_ego.astype(np.float32),
                (W0, H0),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        if cfg.photometric_match:
            warped_prev = self._photometric_align_luma(warped_prev, blur)

        di = cv2.absdiff(blur, warped_prev).astype(np.float32)
        if cfg.gradient_weight > 1e-6:
            gp = self._grad_mag(blur)
            gw = self._grad_mag(warped_prev)
            dg = cv2.absdiff(gp, gw)
            dg = np.clip(dg, 0, 255)
            if dg.max() > 1e-6:
                dg *= 255.0 / (dg.max() + 1e-6)
            fused = (1.0 - cfg.gradient_weight) * di + cfg.gradient_weight * dg
        else:
            fused = di

        fused = np.clip(fused, 0, 255)
        if cfg.residual_median_ksize > 1:
            fused = self._median_blur_residual(
                fused.astype(np.float32), cfg.residual_median_ksize
            )

        mask_raw = self._threshold_residual(fused)
        mask, _ = self._temporal_fuse(mask_raw)

        k_o = max(1, int(cfg.morph_open)) | 1
        k_c = max(1, int(cfg.morph_close)) | 1
        if k_o > 1:
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_o, k_o)),
            )
        if k_c > 1:
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c)),
            )

        if cfg.ignore_border_frac > 0:
            b = int(max(4, min(H0, W0) * cfg.ignore_border_frac))
            mask[:b, :] = 0
            mask[-b:, :] = 0
            mask[:, :b] = 0
            mask[:, -b:] = 0

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes = []
        mr = cfg.box_margin
        for c in contours:
            if not self._filter_contour_geometry(c, fused):
                continue
            x, y, w, h = cv2.boundingRect(c)
            dx = int(round(w * mr))
            dy = int(round(h * mr))
            x1 = max(0, x - dx)
            y1 = max(0, y - dy)
            x2 = min(W0, x + w + dx)
            y2 = min(H0, y + h + dy)
            boxes.append([x1, y1, x2, y2])

        boxes = (
            np.array(boxes, dtype=np.float32)
            if boxes
            else np.zeros((0, 4), dtype=np.float32)
        )

        self._prev_gray = gray.copy()
        self._prev_blur = blur.copy()

        return {
            "mask": mask,
            "mask_raw": mask_raw,
            "diff": fused.astype(np.float32),
            "boxes_xyxy": boxes[: cfg.max_boxes],
            "contours": contours,
            "H": H_ego.astype(np.float32),
            "ego_stats": st,
        }
