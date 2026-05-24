"""DVS-style event motion detector — port of live_esim_webcam.py --clean-preset.

The original ``LogEventMotionDetector`` just thresholds
``|log(I_t) - log(I_{t-1})|``. That's noisy on handheld phone footage:
camera shake fires events everywhere, sensor grain creates random
speckle, H.264 block compression flickers static patches as red/green.

This detector mirrors the strongest preset from ``live_esim_webcam.py``
(``--clean-preset``):

    pre-blur σ → log
    │
    ├─ HomographyEgoCompensator        kill handheld camera shake
    │   (FAST corners + LK flow + RANSAC warpPerspective on baseline)
    │
    ├─ leaky baseline diff             baseline += α·(cur-baseline); reset
    │   diff = cur - aligned_baseline; on/off via ±θ
    │
    ├─ HotPixelMap                     mask pixels firing > rate of time
    ├─ RefractoryFilter                per-pixel cooldown after firing
    ├─ BackgroundActivityFilter        drop isolated (un-clustered) events
    ├─ PersistentBlobTracker  ★ key ★  confirm blobs that survive ≥N frames
    │                                  AND traveled ≥D px → "moving clumps"
    │
    └─ connectedComponents on the surviving event mask → ActivityBox crops

Random grain forms new disconnected blobs every frame → never confirmed →
suppressed. A real drone forms one blob that translates smoothly → confirmed
in ~3 frames → its bbox becomes a YOLO crop.

Drop-in replacement for ``LogEventMotionDetector``: same
``update(frame_bgr) -> list[ActivityBox]`` interface.
"""

from __future__ import annotations

import cv2
import numpy as np

from .log_event_motion import ActivityBox, _box_iou


_LOG_LUT = np.log(np.arange(256, dtype=np.float32) + 1.0)


def _asymmetric_peak_hold(
    prev: float,
    instant: float,
    *,
    attack_alpha: float,
    release_decay: float,
    slow_drop_floor: float,
) -> float:
    """Fast attack, slow release when falling from a high peak.

    Used for per-track ranking metrics (coherent speed, coherence) so a
    drone that briefly decelerates keeps most of its ROI priority until it
    accelerates again. Flickers that never reach ``slow_drop_floor`` are
    not held — only *high* drops are slowed.
    """
    if instant >= prev:
        a = float(np.clip(attack_alpha, 0.05, 1.0))
        return (1.0 - a) * prev + a * instant
    if prev >= slow_drop_floor:
        d = float(np.clip(release_decay, 0.01, 0.9999))
        return max(instant, prev * d)
    a = 0.35
    return (1.0 - a) * prev + a * instant


def _blur_for_events(gray: np.ndarray, blur_sigma: float) -> np.ndarray:
    if blur_sigma <= 0:
        return gray
    k = max(3, int(blur_sigma * 4) | 1)
    return cv2.GaussianBlur(gray, (k, k), blur_sigma)


def _log_u8(gray_u8: np.ndarray) -> np.ndarray:
    return _LOG_LUT[gray_u8]


def _sky_ground_mask(h: int, w: int, sky_frac: float, ground_frac: float) -> np.ndarray:
    """Prefer sky (top) + ground (bottom) for homography — avoid leafy middle."""
    m = np.zeros((h, w), np.uint8)
    if sky_frac > 0:
        m[: max(1, int(h * sky_frac)), :] = 1
    if ground_frac > 0:
        m[max(0, int(h * (1.0 - ground_frac))) :, :] = 1
    return m.astype(bool)


# ---------------------------------------------------------------------------
# Homography ego-motion compensation (FAST + LK + RANSAC)
# ---------------------------------------------------------------------------
class _HomographyEgoCompensator:
    def __init__(
        self,
        h: int,
        w: int,
        flow_scale: float = 0.25,
        max_corners: int = 400,
        ransac_thresh: float = 3.0,
        min_inliers: int = 12,
        sky_frac: float = 0.28,
        ground_frac: float = 0.18,
        mask_sky_ground: bool = True,
        max_shift_frac: float = 0.25,
    ):
        self.h, self.w = h, w
        self.max_corners = max_corners
        self.ransac_thresh = ransac_thresh
        self.min_inliers = min_inliers
        self.max_shift_frac = max_shift_frac
        sw = max(64, int(w * flow_scale))
        sh = max(64, int(h * flow_scale))
        self._sw, self._sh = sw, sh
        self._sg_mask = (
            _sky_ground_mask(sh, sw, sky_frac, ground_frac) if mask_sky_ground else None
        )
        self._fast = cv2.FastFeatureDetector_create(threshold=18, nonmaxSuppression=True)
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self.last_inliers = 0
        self.last_reliable = True

    def reset(self, gray: np.ndarray) -> None:
        self._prev_gray = gray
        self._prev_pts = None
        self.last_inliers = 0
        self.last_reliable = True

    def _detect_points(self, gray_s: np.ndarray) -> np.ndarray:
        kps = self._fast.detect(gray_s, None)
        if not kps:
            return np.empty((0, 1, 2), np.float32)
        pts = np.array([kp.pt for kp in kps], dtype=np.float32).reshape(-1, 1, 2)
        if pts.shape[0] > self.max_corners:
            idx = np.linspace(0, pts.shape[0] - 1, self.max_corners, dtype=np.int32)
            pts = pts[idx]
        if self._sg_mask is not None and pts.shape[0]:
            xi = np.clip(pts[:, 0, 0].astype(np.int32), 0, self._sw - 1)
            yi = np.clip(pts[:, 0, 1].astype(np.int32), 0, self._sh - 1)
            pts = pts[self._sg_mask[yi, xi]]
        return pts

    def compensate(
        self, prev_log: np.ndarray, cur_log: np.ndarray, cur_gray: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Return (aligned_prev_log, reliable)."""
        h, w = self.h, self.w
        if self._prev_gray is None:
            self._prev_gray = cur_gray
            return prev_log, False
        prev_gray = self._prev_gray

        gray_s = cv2.resize(cur_gray, (self._sw, self._sh), interpolation=cv2.INTER_AREA)
        prev_s = cv2.resize(prev_gray, (self._sw, self._sh), interpolation=cv2.INTER_AREA)

        if self._prev_pts is None or self._prev_pts.shape[0] < 8:
            pts0 = self._detect_points(prev_s)
        else:
            pts0 = self._prev_pts

        if pts0.shape[0] < 8:
            self._prev_gray = cur_gray
            self._prev_pts = self._detect_points(gray_s)
            self.last_reliable = False
            return prev_log, False

        pts1, st, _ = cv2.calcOpticalFlowPyrLK(
            prev_s, gray_s, pts0, None,
            winSize=(21, 21), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if pts1 is None or st is None:
            self._prev_gray = cur_gray
            self._prev_pts = self._detect_points(gray_s)
            self.last_reliable = False
            return prev_log, False

        good = st.reshape(-1) == 1
        p0 = pts0[good].reshape(-1, 2)
        p1 = pts1[good].reshape(-1, 2)
        if p0.shape[0] < 8:
            self._prev_gray = cur_gray
            self._prev_pts = self._detect_points(gray_s)
            self.last_reliable = False
            return prev_log, False

        sx = w / self._sw
        sy = h / self._sh
        p0f = p0 * np.array([sx, sy], dtype=np.float32)
        p1f = p1 * np.array([sx, sy], dtype=np.float32)

        H, mask = cv2.findHomography(p0f, p1f, cv2.RANSAC, self.ransac_thresh)
        inliers = int(mask.sum()) if mask is not None else 0
        self.last_inliers = inliers
        reliable = H is not None and inliers >= self.min_inliers

        if reliable and mask is not None:
            inl = mask.ravel().astype(bool)
            if inl.sum() >= 4:
                mean_shift = p1f[inl].mean(axis=0) - p0f[inl].mean(axis=0)
                dx_f, dy_f = float(mean_shift[0]), float(mean_shift[1])
                if (abs(dx_f) > self.max_shift_frac * w
                        or abs(dy_f) > self.max_shift_frac * h):
                    reliable = False

        if not reliable:
            self._prev_gray = cur_gray
            self._prev_pts = self._detect_points(gray_s)
            self.last_reliable = False
            return prev_log, False

        aligned = cv2.warpPerspective(
            prev_log, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        self._prev_pts = pts1.reshape(-1, 1, 2).astype(np.float32)
        if self._prev_pts.shape[0] < 8:
            self._prev_pts = self._detect_points(gray_s)
        self._prev_gray = cur_gray
        self.last_reliable = True
        return aligned, True


# ---------------------------------------------------------------------------
# Hot-pixel / refractory / background-activity filters
# ---------------------------------------------------------------------------
class _HotPixelMap:
    """Pixels firing > max_rate of the time get masked (static flicker, dead)."""

    def __init__(self, h: int, w: int, alpha: float = 0.015, max_rate: float = 0.25,
                 warmup_frames: int = 20):
        self.alpha = float(alpha)
        self.max_rate = float(max_rate)
        self.warmup = int(warmup_frames)
        self._rate = np.zeros((h, w), np.float32)
        self._t = 0
        self.hot_pct = 0.0

    def apply(self, on: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fired = (on | off).astype(np.float32)
        a = self.alpha
        self._rate = (1.0 - a) * self._rate + a * fired
        self._t += 1
        if self._t < self.warmup:
            return on, off
        hot = self._rate > self.max_rate
        self.hot_pct = float(hot.mean() * 100.0)
        return on & ~hot, off & ~hot


class _RefractoryFilter:
    """Per-pixel cooldown (DVS physics)."""

    def __init__(self, h: int, w: int, refractory_ms: float, fps: float):
        self.period = max(0, int(round(refractory_ms * fps / 1000.0)))
        self._last = np.full((h, w), -10_000, np.int32)
        self._t = 0

    def apply(self, on: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.period <= 0:
            return on, off
        cool = (self._t - self._last) < self.period
        on = on & ~cool
        off = off & ~cool
        fired = on | off
        self._last[fired] = self._t
        self._t += 1
        return on, off


class _BackgroundActivityFilter:
    """Drop isolated events — real motion forms spatial+temporal clusters."""

    _NB8 = np.ones((3, 3), np.uint8)

    def __init__(self, h: int, w: int, window_frames: int):
        self.window = max(0, window_frames)
        self._hist: list[np.ndarray] = []

    def apply(self, on: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fired = on | off
        if self.window <= 0 or not fired.any():
            return on, off
        comb = fired.astype(np.uint8)
        nb = cv2.filter2D(comb, cv2.CV_32F, self._NB8, borderType=cv2.BORDER_CONSTANT)
        spatial_ok = nb >= 2.0
        temporal_ok = np.zeros_like(fired)
        for past in self._hist:
            dil = cv2.dilate(past.astype(np.uint8), self._NB8)
            temporal_ok |= dil.astype(bool)
        keep = fired & (spatial_ok | temporal_ok)
        self._hist.append(fired.copy())
        if len(self._hist) > self.window:
            self._hist.pop(0)
        return on & keep, off & keep


# ---------------------------------------------------------------------------
# Persistent blob tracker — "which clump is moving a lot"
# ---------------------------------------------------------------------------
def _lut_label_mask(labels: np.ndarray, n_labels: int, keep_ids: np.ndarray) -> np.ndarray:
    lut = np.zeros(max(n_labels, 1), dtype=np.uint8)
    if keep_ids.size:
        lut[keep_ids] = 1
    return lut[labels].astype(bool)


class _PersistentBlobTracker:
    """Keep events only from blobs whose track has survived ≥ min_age frames AND
    traveled ≥ min_displacement total pixels. Random grain → new disconnected
    blobs each frame → never confirmed. A drone → one coherent blob → confirmed
    within ~3 frames → its bbox is preserved.

    Each confirmed track exposes its smoothed velocity (vx, vy) and speed so
    downstream code can give *moving* clumps more weight and predictive crops.

    Exposes ``confirmed_bboxes`` — list of dicts with keys::

        bbox      (x1, y1, x2, y2)        # in detector (downscaled) coords
        score     float                   # base confidence (age + total disp)
        vx, vy    float                   # smoothed velocity (px/frame)
        speed     float                   # |velocity|
        age       int                     # frames the track has lived
        total_disp float                  # accumulated path length
    """

    def __init__(
        self,
        h: int,
        w: int,
        min_age: int = 3,
        min_displacement: float = 4.0,
        assoc_px: float = 40.0,
        max_blobs: int = 60,
        min_area: int = 3,
        max_age_gap: int = 2,
        velocity_ema: float = 0.5,
        max_area_frac: float = 0.04,
        disp_decay: float = 0.85,
        score_attack_alpha: float = 0.55,
        score_release_decay: float = 0.93,
        score_slow_drop_min_speed: float = 1.5,
        score_slow_drop_min_coherence: float = 0.35,
    ):
        self.h, self.w = h, w
        self.min_age = max(1, int(min_age))
        self.min_displacement = max(0.0, float(min_displacement))
        self.assoc_px = float(assoc_px)
        self.max_blobs = max(4, int(max_blobs))
        self.min_area = max(1, int(min_area))
        self.max_age_gap = max(0, int(max_age_gap))
        self.velocity_ema = float(np.clip(velocity_ema, 0.05, 0.95))
        self.max_area_frac = float(np.clip(max_area_frac, 1e-4, 1.0))
        self._max_blob_area = int(self.max_area_frac * h * w)
        # Exponential decay for the displacement *vector* and path-length
        # scalar. A drone's vector keeps growing in one direction; a flicker's
        # vector self-cancels while its path-length keeps climbing — the
        # ratio (coherence) separates them cleanly.
        self.disp_decay = float(np.clip(disp_decay, 0.05, 0.99))
        self.score_attack_alpha = float(np.clip(score_attack_alpha, 0.05, 1.0))
        self.score_release_decay = float(np.clip(score_release_decay, 0.01, 0.999))
        self.score_slow_drop_min_speed = float(max(0.0, score_slow_drop_min_speed))
        self.score_slow_drop_min_coherence = float(np.clip(score_slow_drop_min_coherence, 0.0, 1.0))
        self.tracks: list[dict] = []
        self.confirmed_bboxes: list[dict] = []
        self.active_confirmed = 0

    def _age_unmatched(self) -> None:
        for t in self.tracks:
            if not t.get("matched", False):
                t["missed"] += 1
                t["cur_label"] = -1
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_age_gap]

    def apply(self, on: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.confirmed_bboxes = []
        for t in self.tracks:
            t["matched"] = False
            t["cur_label"] = -1

        fired = (on | off).astype(np.uint8)
        if not fired.any():
            self._age_unmatched()
            self.active_confirmed = sum(1 for t in self.tracks if t.get("confirmed"))
            return on, off

        n_lab, labels, stats, centroids = cv2.connectedComponentsWithStats(
            fired, connectivity=8,
        )
        if n_lab <= 1:
            self._age_unmatched()
            self.active_confirmed = sum(1 for t in self.tracks if t.get("confirmed"))
            return np.zeros_like(on), np.zeros_like(off)

        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_blob = np.where(areas >= self.min_area)[0]
        if keep_blob.size == 0:
            self._age_unmatched()
            self.active_confirmed = sum(1 for t in self.tracks if t.get("confirmed"))
            return np.zeros_like(on), np.zeros_like(off)
        if keep_blob.size > self.max_blobs:
            order = np.argsort(-areas[keep_blob])
            keep_blob = keep_blob[order[: self.max_blobs]]

        blob_labels = (keep_blob + 1).astype(np.int32)
        blob_xy = centroids[blob_labels].astype(np.float32)
        blob_bboxes = stats[blob_labels]  # rows of [x, y, w, h, area]
        n_blobs = blob_labels.size

        blob_assigned = [-1] * n_blobs
        if self.tracks:
            track_xy = np.array([[t["cx"], t["cy"]] for t in self.tracks], np.float32)
            dx = blob_xy[:, None, 0] - track_xy[None, :, 0]
            dy = blob_xy[:, None, 1] - track_xy[None, :, 1]
            dist = np.sqrt(dx * dx + dy * dy)
            track_used = [False] * len(self.tracks)
            within = dist <= self.assoc_px
            bi_idx, tj_idx = np.where(within)
            pairs = [(float(dist[bi, tj]), int(bi), int(tj))
                     for bi, tj in zip(bi_idx, tj_idx)]
            pairs.sort(key=lambda p: p[0])
            for _, bi, tj in pairs:
                if blob_assigned[bi] >= 0 or track_used[tj]:
                    continue
                blob_assigned[bi] = tj
                track_used[tj] = True
                t = self.tracks[tj]
                cx, cy = float(blob_xy[bi, 0]), float(blob_xy[bi, 1])
                dx = cx - t["cx"]
                dy = cy - t["cy"]
                step = float(np.hypot(dx, dy))
                a = self.velocity_ema
                t["vx"] = (1.0 - a) * t["vx"] + a * dx
                t["vy"] = (1.0 - a) * t["vy"] + a * dy
                # Decayed displacement vector + decayed path length. With
                # β = disp_decay, smooth motion has |disp_vec| ≈ path_len_ema
                # (coherence → 1); flicker self-cancels (coherence → 0).
                b = self.disp_decay
                t["disp_vec_x"] = b * t["disp_vec_x"] + dx
                t["disp_vec_y"] = b * t["disp_vec_y"] + dy
                t["path_len_ema"] = b * t["path_len_ema"] + step
                t["total_disp"] += step
                t["cx"], t["cy"] = cx, cy
                t["age"] += 1
                t["missed"] = 0
                t["cur_label"] = int(blob_labels[bi])
                t["cur_bbox"] = tuple(int(v) for v in blob_bboxes[bi, :4])
                t["matched"] = True
                if t["age"] >= self.min_age and t["total_disp"] >= self.min_displacement:
                    t["confirmed"] = True

        for bi in range(n_blobs):
            if blob_assigned[bi] >= 0:
                continue
            self.tracks.append({
                "age": 1,
                "missed": 0,
                "cx": float(blob_xy[bi, 0]),
                "cy": float(blob_xy[bi, 1]),
                "vx": 0.0,
                "vy": 0.0,
                "disp_vec_x": 0.0,
                "disp_vec_y": 0.0,
                "path_len_ema": 0.0,
                "total_disp": 0.0,
                "rank_coh_speed": 0.0,
                "rank_coherence": 0.0,
                "confirmed": False,
                "cur_label": int(blob_labels[bi]),
                "cur_bbox": tuple(int(v) for v in blob_bboxes[bi, :4]),
                "matched": True,
            })

        self._age_unmatched()
        if len(self.tracks) > self.max_blobs * 2:
            self.tracks.sort(key=lambda t: (-int(t.get("confirmed", False)), -t["age"]))
            self.tracks = self.tracks[: self.max_blobs * 2]

        confirmed_all = [t for t in self.tracks if t.get("confirmed") and t.get("cur_label", -1) > 0]
        # Reject confirmed tracks that cover too much of the frame — those are
        # parallax/ego residuals on textured surfaces, not drones. Drone blobs
        # in event-space are tiny (< a few % of the frame).
        confirmed = []
        for t in confirmed_all:
            x, y, ww, hh = t["cur_bbox"]
            area = int(ww) * int(hh)
            if area <= self._max_blob_area:
                confirmed.append(t)
        self.active_confirmed = len(confirmed)
        if not confirmed:
            return np.zeros_like(on), np.zeros_like(off)

        keep_mask = _lut_label_mask(
            labels, n_lab,
            np.array([t["cur_label"] for t in confirmed], np.int32),
        )
        scale = (1.0 - self.disp_decay)
        for t in confirmed:
            x, y, ww, hh = t["cur_bbox"]
            speed = float(np.hypot(t["vx"], t["vy"]))
            # Coherence: |net displacement vector| / total path length, both
            # taken under the same exponential decay. Smooth motion → 1.0;
            # back-and-forth flicker → near 0.
            disp_mag = float(np.hypot(t["disp_vec_x"], t["disp_vec_y"]))
            path_len = float(t["path_len_ema"])
            coherence = disp_mag / max(path_len, 1e-6) if path_len > 1e-6 else 0.0
            # Coherent per-frame velocity (renormalised by 1 - β so it has
            # the same units as the EMA velocity above).
            coh_vx = float(t["disp_vec_x"]) * scale
            coh_vy = float(t["disp_vec_y"]) * scale
            coh_speed = float(np.hypot(coh_vx, coh_vy))
            coherence = float(np.clip(coherence, 0.0, 1.0))
            # Ranking metrics: fast attack, slow release from peaks so brief
            # deceleration does not crash the ROI score to ~1.
            t["rank_coh_speed"] = _asymmetric_peak_hold(
                float(t.get("rank_coh_speed", 0.0)),
                coh_speed,
                attack_alpha=self.score_attack_alpha,
                release_decay=self.score_release_decay,
                slow_drop_floor=self.score_slow_drop_min_speed,
            )
            t["rank_coherence"] = _asymmetric_peak_hold(
                float(t.get("rank_coherence", 0.0)),
                coherence,
                attack_alpha=self.score_attack_alpha,
                release_decay=self.score_release_decay,
                slow_drop_floor=self.score_slow_drop_min_coherence,
            )
            rank_coh_speed = float(t["rank_coh_speed"])
            rank_coherence = float(t["rank_coherence"])
            if coh_speed > 1e-6:
                dir_scale = rank_coh_speed / coh_speed
            else:
                dir_scale = 1.0
            rank_coh_vx = coh_vx * dir_scale
            rank_coh_vy = coh_vy * dir_scale
            # Base score: track maturity. Velocity / coherence weighting is
            # applied downstream in DvsEventMotionDetector so the policy can
            # be tuned by the user without touching this class.
            base = min(1.0, t["age"] / 10.0) * (1.0 + min(t["total_disp"], 50.0) / 50.0) * 0.5
            self.confirmed_bboxes.append({
                "bbox": (int(x), int(y), int(x + ww), int(y + hh)),
                "score": float(base),
                "vx": float(t["vx"]),
                "vy": float(t["vy"]),
                "speed": speed,
                "coh_vx": coh_vx,
                "coh_vy": coh_vy,
                "coh_speed": coh_speed,
                "coh_vx_rank": rank_coh_vx,
                "coh_vy_rank": rank_coh_vy,
                "coh_speed_rank": rank_coh_speed,
                "coherence": coherence,
                "coherence_rank": rank_coherence,
                "age": int(t["age"]),
                "total_disp": float(t["total_disp"]),
            })
        return on & keep_mask, off & keep_mask


# ---------------------------------------------------------------------------
# Public detector
# ---------------------------------------------------------------------------
class DvsEventMotionDetector:
    """DVS-style event motion → ``list[ActivityBox]`` (drop-in for
    :class:`LogEventMotionDetector`).

    Operates on a downscaled view of the input frame for speed; bboxes are
    upscaled back to full resolution and square-padded the same way as the
    log-only detector.
    """

    def __init__(
        self,
        thresh: float = 0.18,
        downscale: int = 2,
        pad_px: int = 24,
        min_side: int = 320,
        max_side: int = 640,
        blur_sigma: float = 0.8,
        baseline_leak: float = 0.08,
        # ego compensation
        use_ego: bool = True,
        ego_flow_scale: float = 0.25,
        ego_max_corners: int = 400,
        ego_sky: float = 0.28,
        ego_ground: float = 0.18,
        # hot-pixel
        hot_pixel: bool = True,
        hot_pixel_rate: float = 0.25,
        hot_pixel_alpha: float = 0.015,
        # refractory / BA
        refractory_ms: float = 2.0,
        ba_window_ms: float = 10.0,
        source_fps: float = 30.0,
        # blob tracker — the "moving clump" gate
        track_min_age: int = 3,
        track_min_disp: float = 4.0,
        track_assoc_px: float = 40.0,
        track_max_blobs: int = 60,
        track_min_area: int = 3,
        track_max_age_gap: int = 2,
        track_velocity_ema: float = 0.5,
        # giant-blob reject: max blob area as fraction of (downscaled) frame
        track_max_area_frac: float = 0.04,
        # Decay for the displacement-vector / path-length pair used to compute
        # direction coherence. β ≈ 0.85 ⇒ ~7-frame effective window.
        track_disp_decay: float = 0.85,
        # velocity-aware scoring + predictive crops
        velocity_weight: float = 2.5,
        velocity_scale_px: float = 4.0,
        predictive_min_speed: float = 1.5,
        predictive_lookahead_frames: float = 3.0,
        max_predictive_crops: int = 2,
        fast_crop_scale: float = 1.4,
        # area penalty: drones are SMALL — push score down on bigger blobs.
        # `area_penalty_px2` is the blob area (in detector pixels) at which
        # the area factor drops to e^-1; 0 disables.
        area_penalty_px2: float = 600.0,
        # Direction-coherence weighting. A drone moves in one direction
        # frame-after-frame (coherence ≈ 1); a flicker oscillates around the
        # same spot (coherence ≈ 0). The score multiplier is
        #   1 + coherence_weight * coherence**coherence_exp
        # so a drone (≈1) gets a big boost while a flicker is barely changed.
        coherence_weight: float = 4.0,
        coherence_exp: float = 2.0,
        # Predictive crops are gated by coherence too: a flicker has a
        # meaningless "velocity vector", so predicting along it just throws
        # crops into noise. Only emit predictives above this coherence.
        predictive_min_coherence: float = 0.5,
        # Velocity boost is multiplied by coherence**velocity_coherence_gate
        # so a blob must be BOTH fast *and* directionally smooth to get the
        # full speed bonus. A wall flicker can have huge step sizes but low
        # coherence → its effective speed for ranking collapses.
        velocity_coherence_gate: float = 2.0,
        # Penalise tracks whose EMA speed ≫ coherent speed (classic
        # flicker signature: centroid ping-pongs, EMA spikes, net drift low).
        #   jitter_factor = exp(-weight * (1 - coh_speed / ema_speed))
        jitter_penalty_weight: float = 4.0,
        # Asymmetric peak-hold on per-track ranking metrics (fast attack,
        # slow release from high values) so brief deceleration does not
        # crash the ROI score.
        score_attack_alpha: float = 0.55,
        score_release_decay: float = 0.93,
        score_slow_drop_min_speed: float = 1.5,
        score_slow_drop_min_coherence: float = 0.35,
    ) -> None:
        self.thresh = float(thresh)
        self.downscale = max(1, int(downscale))
        self.pad_px = int(pad_px)
        self.min_side = int(min_side)
        self.max_side = int(max_side)
        self.blur_sigma = float(blur_sigma)
        self.baseline_leak = float(baseline_leak)
        self.use_ego = bool(use_ego)
        self.ego_flow_scale = float(ego_flow_scale)
        self.ego_max_corners = int(ego_max_corners)
        self.ego_sky = float(ego_sky)
        self.ego_ground = float(ego_ground)
        self.hot_pixel_enabled = bool(hot_pixel)
        self.hot_pixel_rate = float(hot_pixel_rate)
        self.hot_pixel_alpha = float(hot_pixel_alpha)
        self.refractory_ms = float(refractory_ms)
        self.ba_window_ms = float(ba_window_ms)
        self.source_fps = max(float(source_fps), 1e-3)
        self.track_min_age = int(track_min_age)
        self.track_min_disp = float(track_min_disp)
        self.track_assoc_px = float(track_assoc_px)
        self.track_max_blobs = int(track_max_blobs)
        self.track_min_area = int(track_min_area)
        self.track_max_age_gap = int(track_max_age_gap)
        self.track_velocity_ema = float(track_velocity_ema)
        self.track_max_area_frac = float(np.clip(track_max_area_frac, 1e-4, 1.0))
        self.track_disp_decay = float(np.clip(track_disp_decay, 0.05, 0.99))
        self.velocity_weight = float(max(0.0, velocity_weight))
        self.velocity_scale_px = float(max(1e-3, velocity_scale_px))
        self.predictive_min_speed = float(max(0.0, predictive_min_speed))
        self.predictive_lookahead_frames = float(max(0.0, predictive_lookahead_frames))
        self.max_predictive_crops = int(max(0, max_predictive_crops))
        self.fast_crop_scale = float(max(1.0, fast_crop_scale))
        self.area_penalty_px2 = float(max(0.0, area_penalty_px2))
        self.coherence_weight = float(max(0.0, coherence_weight))
        self.coherence_exp = float(max(0.1, coherence_exp))
        self.predictive_min_coherence = float(np.clip(predictive_min_coherence, 0.0, 1.0))
        self.velocity_coherence_gate = float(max(0.0, velocity_coherence_gate))
        self.jitter_penalty_weight = float(max(0.0, jitter_penalty_weight))
        self.score_attack_alpha = float(np.clip(score_attack_alpha, 0.05, 1.0))
        self.score_release_decay = float(np.clip(score_release_decay, 0.01, 0.999))
        self.score_slow_drop_min_speed = float(max(0.0, score_slow_drop_min_speed))
        self.score_slow_drop_min_coherence = float(np.clip(score_slow_drop_min_coherence, 0.0, 1.0))

        self._h = self._w = 0
        self._baseline: np.ndarray | None = None
        self._prev_gray_full: np.ndarray | None = None
        self._homography: _HomographyEgoCompensator | None = None
        self._hot_pixel: _HotPixelMap | None = None
        self._refractory: _RefractoryFilter | None = None
        self._ba: _BackgroundActivityFilter | None = None
        self._tracker: _PersistentBlobTracker | None = None

        self._last_delta: np.ndarray | None = None
        self._last_fired: np.ndarray | None = None

        # debug / stats
        self.last_ego_reliable = True
        self.last_ego_inliers = 0
        self.last_hot_pct = 0.0
        self.last_active_confirmed = 0
        self.last_max_speed_pxf = 0.0    # full-resolution px/frame
        self.last_n_predictive = 0       # extra (lookahead) crops emitted
        self.last_max_coherence = 0.0    # max direction-persistence ∈ [0,1]
        self.last_max_jitter = 0.0       # max (1 - coh_speed/ema_speed) ∈ [0,1]

    # Compatibility alias so existing visualization code (which peeks at
    # ``self.motion._last_delta`` to render the heatmap) keeps working.
    @property
    def thresh_for_heatmap(self) -> float:
        return self.thresh

    def _init_state(self, h: int, w: int) -> None:
        self._h, self._w = h, w
        ba_frames = int(round(self.ba_window_ms * self.source_fps / 1000.0))
        if self.ba_window_ms > 0 and ba_frames < 1:
            ba_frames = 1
        if self.use_ego:
            self._homography = _HomographyEgoCompensator(
                h, w,
                flow_scale=self.ego_flow_scale,
                max_corners=self.ego_max_corners,
                sky_frac=self.ego_sky,
                ground_frac=self.ego_ground,
            )
        if self.hot_pixel_enabled:
            self._hot_pixel = _HotPixelMap(
                h, w, alpha=self.hot_pixel_alpha, max_rate=self.hot_pixel_rate,
            )
        if self.refractory_ms > 0:
            self._refractory = _RefractoryFilter(h, w, self.refractory_ms, self.source_fps)
        if ba_frames > 0:
            self._ba = _BackgroundActivityFilter(h, w, ba_frames)
        self._tracker = _PersistentBlobTracker(
            h, w,
            min_age=self.track_min_age,
            min_displacement=self.track_min_disp,
            assoc_px=self.track_assoc_px,
            max_blobs=self.track_max_blobs,
            min_area=self.track_min_area,
            max_age_gap=self.track_max_age_gap,
            velocity_ema=self.track_velocity_ema,
            max_area_frac=self.track_max_area_frac,
            disp_decay=self.track_disp_decay,
            score_attack_alpha=self.score_attack_alpha,
            score_release_decay=self.score_release_decay,
            score_slow_drop_min_speed=self.score_slow_drop_min_speed,
            score_slow_drop_min_coherence=self.score_slow_drop_min_coherence,
        )

    def _prep_gray(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (gray_small_u8, log_small_f32) at downscaled resolution."""
        if self.downscale > 1:
            small = cv2.resize(
                frame_bgr,
                (frame_bgr.shape[1] // self.downscale,
                 frame_bgr.shape[0] // self.downscale),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = _blur_for_events(gray, self.blur_sigma)
        return gray, _log_u8(gray)

    def update(self, frame_bgr: np.ndarray) -> list[ActivityBox]:
        gray, cur_log = self._prep_gray(frame_bgr)
        h_s, w_s = cur_log.shape

        if self._baseline is None or (h_s, w_s) != (self._h, self._w):
            self._init_state(h_s, w_s)
            self._baseline = cur_log.copy()
            self._prev_gray_full = gray
            if self._homography is not None:
                self._homography.reset(gray)
            self._last_delta = np.zeros_like(cur_log)
            return []

        # 1) ego-align the leaky baseline to the current camera pose
        if self._homography is not None:
            aligned_baseline, reliable = self._homography.compensate(
                self._baseline, cur_log, gray,
            )
            self.last_ego_reliable = reliable
            self.last_ego_inliers = self._homography.last_inliers
        else:
            aligned_baseline = self._baseline
            self.last_ego_reliable = True

        # 2) DVS diff
        diff = cur_log - aligned_baseline
        self._last_delta = diff
        on = diff > self.thresh
        off = diff < -self.thresh

        # 3) hot-pixel mask
        if self._hot_pixel is not None:
            on, off = self._hot_pixel.apply(on, off)
            self.last_hot_pct = self._hot_pixel.hot_pct

        # 4) refractory (per-pixel cooldown)
        if self._refractory is not None:
            on, off = self._refractory.apply(on, off)

        # 5) background-activity (drop isolated events)
        if self._ba is not None:
            on, off = self._ba.apply(on, off)

        # 6) persistent blob tracker — only confirmed *moving* clumps pass
        assert self._tracker is not None
        on, off = self._tracker.apply(on, off)
        self.last_active_confirmed = self._tracker.active_confirmed

        # 7) leaky baseline update + hard-reset at fired pixels (DVS physics)
        fired = on | off
        self._last_fired = fired
        self._baseline = self._baseline + self.baseline_leak * (cur_log - self._baseline)
        self._baseline[fired] = cur_log[fired]
        self._prev_gray_full = gray

        # 8) emit ActivityBox per confirmed track at full-resolution
        return self._bboxes_to_activity(frame_bgr.shape[1], frame_bgr.shape[0])

    def _bboxes_to_activity(self, W: int, H: int) -> list[ActivityBox]:
        """Convert confirmed tracks into ``ActivityBox`` crops.

        Movers (high speed) get:
          * a higher score, via ``velocity_weight`` (a streaking drone
            outranks a slow-drifting flicker by `1 + w` ≈ 3.5×);
          * a *larger* crop (motion blur margin), via ``fast_crop_scale``;
          * extra **predictive crops** centered along the velocity vector at
            ``predictive_lookahead_frames`` ahead, capped by
            ``max_predictive_crops``. These cover where the drone *will be*,
            which is where YOLO needs to look on the next 1–3 frames.
        """
        assert self._tracker is not None
        self.last_max_speed_pxf = 0.0
        self.last_max_coherence = 0.0
        self.last_max_jitter = 0.0
        self.last_n_predictive = 0
        if not self._tracker.confirmed_bboxes:
            return []
        ds = self.downscale
        out: list[ActivityBox] = []

        for tr in self._tracker.confirmed_bboxes:
            x1s, y1s, x2s, y2s = tr["bbox"]
            blob_area_px = max(1, (x2s - x1s) * (y2s - y1s))   # in detector px
            x1 = max(0, x1s * ds)
            y1 = max(0, y1s * ds)
            x2 = min(W, x2s * ds)
            y2 = min(H, y2s * ds)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            bw = max(float(x2 - x1), 4.0)
            bh = max(float(y2 - y1), 4.0)

            # Two velocities are available per track:
            #   - EMA velocity:    fast to react, noisy on jittery blobs
            #   - Coherent vel:    averaged through direction-persistence;
            #                      ≈ 0 for back-and-forth flicker, ≈ smooth
            #                      step for a real drone.
            # For predictive crops we use the *coherent* vector — predicting
            # along EMA velocity is meaningless for a wobbling blob.
            ema_speed_full = tr["speed"] * ds
            # Instantaneous metrics (debug / jitter) vs peak-held ranking
            # metrics (ROI score — slow release when decelerating).
            coh_speed_full = tr["coh_speed_rank"] * ds
            coh_vx_full = tr["coh_vx_rank"] * ds
            coh_vy_full = tr["coh_vy_rank"] * ds
            coherence = float(tr["coherence_rank"])
            if coh_speed_full > self.last_max_speed_pxf:
                self.last_max_speed_pxf = coh_speed_full
            if coherence > self.last_max_coherence:
                self.last_max_coherence = coherence
            if ema_speed_full > 1e-3:
                jitter = float(np.clip(1.0 - coh_speed_full / ema_speed_full, 0.0, 1.0))
            else:
                jitter = 0.0
            if jitter > self.last_max_jitter:
                self.last_max_jitter = jitter

            # 1) Velocity boost — only coherent displacement counts. A wall
            #    flicker can have 10× the raw step size of a drone but its
            #    effective speed for ranking is coh_speed * coherence^gate.
            coh_gate = coherence ** self.velocity_coherence_gate
            effective_speed = coh_speed_full * coh_gate
            speed_factor = float(np.tanh(effective_speed / self.velocity_scale_px))

            # 2) Coherence multiplier (direction persistence on its own).
            coh_factor = coherence ** self.coherence_exp
            coherence_mult = 1.0 + self.coherence_weight * coh_factor

            # 3) Jitter penalty — EMA speed ≫ coherent speed means the blob
            #    centroid is ping-ponging even if occasional steps align.
            if self.jitter_penalty_weight > 0.0:
                jitter_factor = float(np.exp(-self.jitter_penalty_weight * jitter))
            else:
                jitter_factor = 1.0

            # 4) Area penalty: small blobs (drone) keep their score; large
            #    blobs (wall residuals) are crushed.
            if self.area_penalty_px2 > 0:
                area_factor = float(np.exp(-blob_area_px / self.area_penalty_px2))
            else:
                area_factor = 1.0

            score = (
                float(tr["score"])
                * (1.0 + self.velocity_weight * speed_factor)
                * coherence_mult
                * jitter_factor
                * area_factor
            )

            # 5) Crop side — enlarged for coherent fast movers only.
            scale = 1.0 + (self.fast_crop_scale - 1.0) * speed_factor * coh_gate
            base_side = max(bw, bh) * scale + 2 * self.pad_px
            base_side_i = self._snap_crop_side(base_side)

            out.append(self._make_box(cx, cy, base_side_i, W, H, score, source="event"))

            # 6) Predictive crops. Requirements (all must hold):
            #    - lookahead enabled
            #    - track is coherent (smooth motion, not flicker)
            #    - coherent speed is above the floor
            if (self.max_predictive_crops <= 0
                    or self.predictive_lookahead_frames <= 0
                    or coherence < self.predictive_min_coherence
                    or coh_speed_full < self.predictive_min_speed * ds):
                continue
            n_pred = int(min(
                self.max_predictive_crops,
                int(np.ceil(coh_speed_full / max(self.velocity_scale_px * ds, 1e-3))),
            ))
            for k in range(1, n_pred + 1):
                lookahead = self.predictive_lookahead_frames * (k / max(n_pred, 1))
                px = cx + coh_vx_full * lookahead
                py = cy + coh_vy_full * lookahead
                pred_score = score * (0.9 ** k)
                out.append(
                    self._make_box(px, py, base_side_i, W, H, pred_score, source="event_pred")
                )
                self.last_n_predictive += 1

        out.sort(key=lambda b: b.score, reverse=True)
        return _merge_overlapping(out)

    def _snap_crop_side(self, side_f: float) -> int:
        side = int(round(side_f))
        side = max(self.min_side, min(self.max_side, side))
        side -= side % 2
        return max(2, side)

    def _make_box(
        self,
        cx: float,
        cy: float,
        side: int,
        W: int,
        H: int,
        score: float,
        *,
        source: str = "event",
    ) -> ActivityBox:
        x0 = int(round(cx - side * 0.5))
        y0 = int(round(cy - side * 0.5))
        x0 = max(0, min(x0, max(0, W - side)))
        y0 = max(0, min(y0, max(0, H - side)))
        x1 = min(W, x0 + side)
        y1 = min(H, y0 + side)
        return ActivityBox(x0, y0, x1, y1, float(score), source=source)


def _merge_overlapping(boxes: list[ActivityBox], iou_thr: float = 0.45) -> list[ActivityBox]:
    if len(boxes) <= 1:
        return boxes
    kept: list[ActivityBox] = []
    for b in boxes:
        if any(_box_iou(b, k) > iou_thr for k in kept):
            continue
        kept.append(b)
    return kept
