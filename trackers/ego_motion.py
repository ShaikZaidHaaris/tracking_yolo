"""Robust monocular ego-motion (camera motion) from video.

Designed for handheld / PTZ drone surveillance footage where:
  * Most of the scene is distant static structure or sky.
  * Moving targets (other drones) violate the rigid-scene assumption.

Algorithm (stronger than vanilla sparseOptFlow in GMC):
  1. Shi-Tomasi corners on a weighted grid + optional sky emphasis + optional
     detection masking (exclude known moving boxes).
  2. Pyramid Lucas-Kanade tracking prev → curr.
  3. Forward-backward consistency: curr → prev round-trip; discard unstable pts.
  4. estimateAffinePartial2D(..., RANSAC) → similarity + translation (4-DOF).
  5. Accept only if inlier ratio ≥ min_inlier_ratio; else identity.
  6. Optional exponential smoothing on (θ, tx, ty, s) for jitter reduction.

Output affine H (2×3) matches OpenCV / BoT-SORT GMC convention:
    p_curr ≈ R @ p_prev + t   where R is 2×2 rotation × uniform scale.

Coordinate frame: points are in **full-resolution** pixel coords (same as GMC
after upscaling when downscale > 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class EgoMotionStats:
    n_corners: int = 0
    n_fb_inliers: int = 0
    n_ransac_inliers: int = 0
    inlier_ratio: float = 0.0
    theta_deg: float = 0.0
    scale: float = 1.0
    tx: float = 0.0
    ty: float = 0.0
    used_fallback_identity: bool = False


@dataclass
class RobustEgoMotionConfig:
    downscale: int = 2
    max_corners: int = 4000
    quality_level: float = 0.001
    min_distance: int = 5
    block_size: int = 7
    lk_win: tuple[int, int] = (31, 31)
    lk_max_level: int = 4
    fb_error_thresh: float = 1.5
    ransac_reproj_thresh: float = 3.0
    min_pts_affine: int = 12
    min_inlier_ratio: float = 0.35
    sky_band: float = 0.55
    smooth_alpha: float = 0.35
    smooth_rot_deg_max_step: float = 8.0
    smooth_trans_px_max_step: float = 120.0
    # Geometry: `affine` = similarity (BoT-SORT style); `homography` = 8-DOF
    # planar warp — much better for sky/sea / mixed-depth handheld footage where
    # a single similarity leaves massive compensation error (whole frame “moves”).
    geometry: str = "affine"
    homography_reproj_thresh: float = 4.0
    min_pts_homography: int = 10


class RobustAffineEgoMotion:
    """Stateful frame-to-frame robust affine estimator."""

    def __init__(self, cfg: RobustEgoMotionConfig | None = None) -> None:
        self.cfg = cfg or RobustEgoMotionConfig()
        self._prev_gray_ds: np.ndarray | None = None
        self._initialized = False
        self._theta_s: float | None = None
        self._tx_s: float | None = None
        self._ty_s: float | None = None
        self._s_s: float | None = None
        # Last frame's full-res warp for motion.py homography path (prev → curr)
        self._last_homography_3x3: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray_ds = None
        self._initialized = False
        self._theta_s = self._tx_s = self._ty_s = self._s_s = None
        self._last_homography_3x3 = None

    @staticmethod
    def _det_mask_ds(shape_hw: tuple[int, int], dets_tlbr: np.ndarray | None,
                     scale: float) -> np.ndarray | None:
        if dets_tlbr is None or len(dets_tlbr) == 0:
            return None
        H, W = shape_hw
        m = np.ones((H, W), dtype=np.uint8) * 255
        for b in dets_tlbr:
            x1 = int(max(0, b[0] / scale))
            y1 = int(max(0, b[1] / scale))
            x2 = int(min(W, np.ceil(b[2] / scale)))
            y2 = int(min(H, np.ceil(b[3] / scale)))
            if x2 > x1 and y2 > y1:
                m[y1:y2, x1:x2] = 0
        return m

    def _good_corners(self, gray_ds: np.ndarray,
                      mask: np.ndarray | None) -> np.ndarray | None:
        cfg = self.cfg
        pts = cv2.goodFeaturesToTrack(
            gray_ds,
            maxCorners=cfg.max_corners,
            qualityLevel=cfg.quality_level,
            minDistance=cfg.min_distance,
            blockSize=cfg.block_size,
            mask=mask,
        )
        return pts

    def _sample_corners(self, gray_ds: np.ndarray,
                        mask_exclude: np.ndarray | None) -> np.ndarray | None:
        """Sky-first: prefer upper sky_band of frame (drone footage), then fall back."""
        cfg = self.cfg
        H, _ = gray_ds.shape[:2]

        def intersect_masks(*masks):
            out = None
            for m in masks:
                if m is None:
                    continue
                out = m if out is None else cv2.bitwise_and(out, m)
            return out

        sky_m = None
        if cfg.sky_band < 1.0:
            sky_m = np.zeros_like(gray_ds, dtype=np.uint8)
            sky_m[: max(1, int(cfg.sky_band * H)), :] = 255

        order = []
        order.append(intersect_masks(mask_exclude, sky_m))
        order.append(mask_exclude)
        order.append(sky_m)
        order.append(None)

        seen = set()
        for mk in order:
            key = id(mk) if mk is not None else None
            if key in seen:
                continue
            seen.add(key)
            pts = self._good_corners(gray_ds, mk)
            if pts is not None and len(pts) >= cfg.min_pts_affine:
                return pts.astype(np.float32)

        pts = self._good_corners(gray_ds, mask_exclude)
        if pts is None or len(pts) < cfg.min_pts_affine:
            pts = cv2.goodFeaturesToTrack(
                gray_ds,
                maxCorners=cfg.max_corners,
                qualityLevel=max(cfg.quality_level * 0.25, 1e-6),
                minDistance=max(2, cfg.min_distance // 2),
                blockSize=cfg.block_size,
                mask=None,
            )
        return pts.astype(np.float32) if pts is not None else None

    def estimate(
        self,
        frame_bgr: np.ndarray,
        detections_tlbr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, EgoMotionStats]:
        """Return (H_2x3_fullres, stats). First frame returns identity."""
        cfg = self.cfg
        ds = max(1, int(cfg.downscale))
        H0, W0 = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if ds > 1:
            gray_ds = cv2.resize(gray, (W0 // ds, H0 // ds),
                                  interpolation=cv2.INTER_AREA)
        else:
            gray_ds = gray

        stats = EgoMotionStats()
        H = np.eye(2, 3, dtype=np.float64)

        mask_ex = self._det_mask_ds(gray_ds.shape[:2], detections_tlbr, float(ds))

        if not self._initialized:
            self._prev_gray_ds = gray_ds.copy()
            self._initialized = True
            return H.astype(np.float64), stats

        prev_pts = self._sample_corners(gray_ds, mask_ex)
        if prev_pts is None or len(prev_pts) < cfg.min_pts_affine:
            self._prev_gray_ds = gray_ds.copy()
            stats.used_fallback_identity = True
            return H.astype(np.float64), stats

        lk_params = dict(
            winSize=cfg.lk_win,
            maxLevel=cfg.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
        )
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray_ds, gray_ds,
                                              prev_pts, None, **lk_params)
        rev, st_rev, _ = cv2.calcOpticalFlowPyrLK(gray_ds, self._prev_gray_ds,
                                                  nxt, None, **lk_params)

        if nxt is None or rev is None:
            self._prev_gray_ds = gray_ds.copy()
            stats.used_fallback_identity = True
            return H.astype(np.float64), stats

        st = st.reshape(-1)
        st_rev = st_rev.reshape(-1)
        prev_xy = prev_pts.reshape(-1, 2)
        nxt_xy = nxt.reshape(-1, 2)
        rev_xy = rev.reshape(-1, 2)
        fb_err = np.linalg.norm(prev_xy - rev_xy, axis=1)

        fb_ok = (st == 1) & (st_rev == 1) & (fb_err < cfg.fb_error_thresh)
        stats.n_corners = int(len(prev_xy))
        stats.n_fb_inliers = int(fb_ok.sum())

        if fb_ok.sum() < cfg.min_pts_affine:
            self._prev_gray_ds = gray_ds.copy()
            stats.used_fallback_identity = True
            return H.astype(np.float64), stats

        p0 = prev_xy[fb_ok].astype(np.float32)
        p1 = nxt_xy[fb_ok].astype(np.float32)

        self._last_homography_3x3 = None

        # ----- Homography (planar) warp: better when affine leaves global residue -----
        if cfg.geometry == "homography":
            H_ds, hom_mask = cv2.findHomography(
                p0, p1,
                method=cv2.RANSAC,
                ransacReprojThreshold=cfg.homography_reproj_thresh,
                maxIters=6000,
                confidence=0.995,
            )
            if H_ds is not None and hom_mask is not None:
                n_h = int(hom_mask.sum())
                ratio_h = n_h / max(len(p0), 1)
                if n_h >= cfg.min_pts_homography and ratio_h >= cfg.min_inlier_ratio:
                    S = np.diag([1.0 / ds, 1.0 / ds, 1.0])
                    Si = np.diag([float(ds), float(ds), 1.0])
                    self._last_homography_3x3 = (Si @ H_ds @ S).astype(np.float64)
                    stats.n_ransac_inliers = n_h
                    stats.inlier_ratio = ratio_h
                    hf = self._last_homography_3x3
                    stats.theta_deg = float(
                        np.degrees(np.arctan2(hf[1, 0], hf[0, 0]))
                    )
                    stats.scale = float(np.linalg.norm(hf[:2, 0]))
                    stats.tx = float(hf[0, 2])
                    stats.ty = float(hf[1, 2])
                    self._prev_gray_ds = gray_ds.copy()
                    # Callers that warp use _last_homography_3x3; 2×3 unused for perspective.
                    return np.eye(2, 3, dtype=np.float64), stats

        A, inl = cv2.estimateAffinePartial2D(
            p0, p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_reproj_thresh,
            maxIters=5000,
            confidence=0.995,
        )
        if A is None:
            self._prev_gray_ds = gray_ds.copy()
            stats.used_fallback_identity = True
            return H.astype(np.float64), stats

        inl = inl.reshape(-1) if inl is not None else np.ones(len(p0), dtype=np.uint8)
        n_inl = int(inl.sum())
        stats.n_ransac_inliers = n_inl
        stats.inlier_ratio = n_inl / max(len(p0), 1)

        if stats.inlier_ratio < cfg.min_inlier_ratio or n_inl < cfg.min_pts_affine:
            self._prev_gray_ds = gray_ds.copy()
            stats.used_fallback_identity = True
            return np.eye(2, 3, dtype=np.float64), stats

        Rpart = A[:2, :2]
        th = float(np.degrees(np.arctan2(Rpart[1, 0], Rpart[0, 0])))
        sc = float(np.linalg.norm(Rpart[:, 0]))
        tx_ds = float(A[0, 2])
        ty_ds = float(A[1, 2])

        if ds > 1:
            tx_ds *= ds
            ty_ds *= ds

        stats.theta_deg = th
        stats.scale = sc
        stats.tx = tx_ds
        stats.ty = ty_ds

        # temporal EMA on similarity params (reduces handheld jitter)
        a = np.clip(cfg.smooth_alpha, 0.0, 0.999)
        if self._theta_s is None:
            self._theta_s, self._tx_s, self._ty_s, self._s_s = th, tx_ds, ty_ds, sc
        else:
            # unwrap angle near previous smoothed value
            th_u = th
            while th_u - self._theta_s > 180:
                th_u -= 360
            while th_u - self._theta_s < -180:
                th_u += 360
            dth = th_u - self._theta_s
            if abs(dth) > cfg.smooth_rot_deg_max_step:
                th_u = self._theta_s + float(np.clip(
                    dth, -cfg.smooth_rot_deg_max_step, cfg.smooth_rot_deg_max_step))
            th_sm = a * self._theta_s + (1.0 - a) * th_u

            def ema_clip(prev: float, raw: float, max_step: float) -> float:
                d = float(raw - prev)
                d = float(np.clip(d, -max_step, max_step))
                raw_c = prev + d
                return a * prev + (1.0 - a) * raw_c

            tx_sm = ema_clip(self._tx_s, tx_ds, cfg.smooth_trans_px_max_step)
            ty_sm = ema_clip(self._ty_s, ty_ds, cfg.smooth_trans_px_max_step)
            sc_sm = a * self._s_s + (1.0 - a) * sc

            self._theta_s, self._tx_s, self._ty_s, self._s_s = th_sm, tx_sm, ty_sm, sc_sm
            th, tx_ds, ty_ds, sc = th_sm, tx_sm, ty_sm, sc_sm

        stats.theta_deg = th
        stats.scale = sc
        stats.tx = tx_ds
        stats.ty = ty_ds

        rad = np.radians(th)
        c, s = np.cos(rad), np.sin(rad)
        H = np.array(
            [[sc * c, -sc * s, tx_ds],
             [sc * s, sc * c, ty_ds]],
            dtype=np.float64,
        )

        self._prev_gray_ds = gray_ds.copy()
        return H.astype(np.float64), stats


def accumulate_velocity(H_chain: list[np.ndarray]) -> tuple[float, float, float]:
    """Rough cumulative translation and rotation (compose affines)."""
    T = np.eye(3)
    for H in H_chain:
        M = np.vstack([H, [0, 0, 1]])
        T = M @ T
    R = T[:2, :2]
    th = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return float(T[0, 2]), float(T[1, 2]), th
