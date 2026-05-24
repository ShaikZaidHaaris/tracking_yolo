"""Log-luminance change blobs — RGB mimic of event-camera activity regions.

Event cameras fire on *log-intensity* changes. We approximate that from
frame pairs:

    Δlog(I) = log(I_t + ε) - log(I_{t-1} + ε)

and threshold |Δlog(I)| to build an activity mask, then extract bounding
boxes for focused YOLO crops (see ``event_discovery.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ActivityBox:
    """Axis-aligned square crop in full-frame pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    source: str = "event"  # "event" | "track"


class LogEventMotionDetector:
    """Stateful detector: call ``update(frame_bgr)`` once per frame."""

    def __init__(
        self,
        thresh: float = 0.12,
        downscale: int = 4,
        min_area: int = 12,
        pad_px: int = 24,
        min_side: int = 64,
        max_side: int = 640,
        persist_frames: int = 2,
        morph_kernel: int = 3,
    ) -> None:
        self.thresh = float(thresh)
        self.downscale = max(1, int(downscale))
        self.min_area = int(min_area)
        self.pad_px = int(pad_px)
        self.min_side = int(min_side)
        self.max_side = int(max_side)
        self.persist_frames = max(1, int(persist_frames))
        self.morph_kernel = max(1, int(morph_kernel))

        self._prev_log: np.ndarray | None = None
        self._mask_history: list[np.ndarray] = []
        self._last_delta: np.ndarray | None = None
        self._last_effective_mask: np.ndarray | None = None

    @staticmethod
    def _log_luma(gray01: np.ndarray) -> np.ndarray:
        return np.log(gray01.astype(np.float32) + 1e-4)

    def update(self, frame_bgr: np.ndarray) -> list[ActivityBox]:
        import cv2

        H, W = frame_bgr.shape[:2]
        ds = self.downscale
        small = cv2.resize(frame_bgr, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        log_i = self._log_luma(gray)

        boxes: list[ActivityBox] = []
        if self._prev_log is not None and self._prev_log.shape == log_i.shape:
            delta = log_i - self._prev_log
            self._last_delta = delta
            activity = (np.abs(delta) > self.thresh).astype(np.uint8)

            if self.morph_kernel > 1:
                k = self.morph_kernel
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                activity = cv2.morphologyEx(activity, cv2.MORPH_CLOSE, kernel)
                activity = cv2.morphologyEx(activity, cv2.MORPH_OPEN, kernel)

            if self.persist_frames > 1:
                self._mask_history.append(activity)
                if len(self._mask_history) > self.persist_frames:
                    self._mask_history.pop(0)
                stack = np.stack(self._mask_history, axis=0)
                # OR over the last K frames (moving objects rarely hit the
                # same downscaled pixel twice; old AND logic suppressed all crops).
                effective = (stack.max(axis=0) > 0).astype(np.uint8)
            else:
                effective = activity

            self._last_effective_mask = effective
            boxes = self._mask_to_boxes(effective, delta, ds, W, H)

        self._prev_log = log_i
        return boxes

    def _mask_to_boxes(
        self,
        mask: np.ndarray,
        delta: np.ndarray,
        ds: int,
        W: int,
        H: int,
    ) -> list[ActivityBox]:
        import cv2

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out: list[ActivityBox] = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_area:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            x1 = x * ds
            y1 = y * ds
            x2 = min(W, (x + w) * ds)
            y2 = min(H, (y + h) * ds)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            bw = max(float(x2 - x1), 4.0)
            bh = max(float(y2 - y1), 4.0)
            side = int(round(max(bw, bh) + 2 * self.pad_px))
            side = max(self.min_side, min(self.max_side, side))
            side -= side % 2
            x0 = int(round(cx - side * 0.5))
            y0 = int(round(cy - side * 0.5))
            x0 = max(0, min(x0, W - side))
            y0 = max(0, min(y0, H - side))
            x1f, y1f = x0, y0
            x2f, y2f = x0 + side, y0 + side
            patch = delta[y : y + h, x : x + w]
            score = float(np.abs(patch).mean()) if patch.size else self.thresh
            out.append(ActivityBox(x1f, y1f, x2f, y2f, score, source="event"))

        out.sort(key=lambda b: b.score, reverse=True)
        return self._merge_overlapping(out)

    @staticmethod
    def _merge_overlapping(boxes: list[ActivityBox], iou_thr: float = 0.45) -> list[ActivityBox]:
        if len(boxes) <= 1:
            return boxes
        kept: list[ActivityBox] = []
        for b in boxes:
            dup = False
            for k in kept:
                if _box_iou(b, k) > iou_thr:
                    dup = True
                    break
            if not dup:
                kept.append(b)
        return kept

    def render_debug(
        self,
        frame_bgr: np.ndarray,
        boxes: list[ActivityBox],
        *,
        track_boxes: list[ActivityBox] | None = None,
    ) -> np.ndarray:
        """Dim frame + heatmap; cyan=event crops, orange=track-prior crops."""
        import cv2

        vis = (frame_bgr.astype(np.float32) * 0.25).astype(np.uint8)
        H, W = frame_bgr.shape[:2]
        if self._last_delta is not None:
            heat = np.abs(self._last_delta)
            heat = (255.0 * np.clip(heat / max(self.thresh * 3.0, 1e-6), 0, 1)).astype(np.uint8)
            heat = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
            heat_c = cv2.applyColorMap(heat, cv2.COLORMAP_HOT)
            vis = cv2.addWeighted(vis, 0.5, heat_c, 0.5, 0)

        track_boxes = track_boxes or []
        for i, b in enumerate(track_boxes):
            cv2.rectangle(vis, (b.x1, b.y1), (b.x2 - 1, b.y2 - 1), (255, 200, 0), 3)
            cv2.putText(
                vis, f"trk{i}", (b.x1 + 4, b.y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2, cv2.LINE_AA,
            )
        for i, b in enumerate(boxes):
            if b.source == "track":
                continue
            cv2.rectangle(vis, (b.x1, b.y1), (b.x2 - 1, b.y2 - 1), (0, 255, 255), 3)
            cv2.putText(
                vis, f"evt{i}:{b.score:.2f}", (b.x1 + 4, b.y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA,
            )
        ne = sum(1 for b in boxes if b.source != "track")
        nt = len(track_boxes)
        msg = (f"full@640 + {nt} track crop(s) + {ne} event crop(s)"
               if (nt or ne) else "full@640 only (no extra crops)")
        cv2.putText(vis, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(vis, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return vis


def _box_iou(a: ActivityBox, b: ActivityBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    aa = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
    ab = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
    return inter / (aa + ab - inter + 1e-9)
