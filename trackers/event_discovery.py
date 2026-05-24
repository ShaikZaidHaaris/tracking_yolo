"""Full-frame + smart-tiled track-prior tiles + log-event discovery crops.

Each frame:
  1. Full image downscaled to ``full_pass_imgsz`` (default 640) + ensemble.
  2. 640×640 **tiles** that overlap any track center (± pad) — same rule as
     ``SmartTiledYolo`` track-prior gate, not square zoom crops.
  3. Square crops on |Δlog(luma)| activity blobs (event discovery only).
  4. NMS merge → tracker.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from .log_event_motion import ActivityBox, LogEventMotionDetector, _box_iou
from .tiled_inference import _Tile, _nms, _slice


class _MotionDetector(Protocol):
    """Minimal interface every motion backend must satisfy."""

    thresh: float
    _last_delta: np.ndarray | None

    def update(self, frame_bgr: np.ndarray) -> list[ActivityBox]: ...


class EventDiscoveryDetector:
    """Full-frame + tiled track priors + event-motion crops.

    The motion backend is pluggable. By default this uses
    :class:`LogEventMotionDetector` (basic |Δlog(luma)| thresholding). For
    handheld / grainy footage, pass a :class:`DvsEventMotionDetector` instance
    via ``motion_detector`` — it adds homography ego-compensation, a leaky
    DVS baseline, hot-pixel masking, and a *persistent blob tracker* that only
    promotes clumps that move coherently for several frames.
    """

    def __init__(
        self,
        yolo: Callable[..., np.ndarray],
        *,
        discovery_conf: float | None = None,
        crop_imgsz: int = 640,
        max_rois: int = 8,
        full_pass: bool = True,
        full_pass_imgsz: int | None = None,
        nms_iou: float = 0.5,
        motion_thresh: float = 0.12,
        motion_downscale: int = 4,
        motion_min_area: int = 12,
        motion_pad: int = 24,
        motion_min_crop: int = 256,
        motion_max_crop: int = 640,
        motion_persist: int = 1,
        motion_detector: _MotionDetector | None = None,
        full_pass_every: int = 0,
        pad_track_prior: int = 32,
        tile_size: int = 640,
        tile_overlap: float = 0.25,
        min_show_score: float = 0.0,
        crop_yolo: Callable[..., np.ndarray] | None = None,
        event_crop_yolo: Callable[..., np.ndarray] | None = None,
    ) -> None:
        self.yolo = yolo
        # Separate callable for crops (track tiles + event crops). When the
        # main `yolo` is wrapped in EnsembleDetector for full-frame multi-
        # scale + WBF, crops can skip ensemble (the drone is already big in
        # the zoomed crop, so the extra passes buy little but cost K×).
        self.crop_yolo = crop_yolo if crop_yolo is not None else yolo
        # Dedicated event-feed detector: only the DVS / event-discovery crops
        # are routed here. Useful for A/B'ing a specialised "event-camera"
        # model against the main full-frame detector. None ⇒ reuse crop_yolo.
        self.event_crop_yolo = (event_crop_yolo if event_crop_yolo is not None
                                else self.crop_yolo)
        self.discovery_conf = discovery_conf
        self.crop_imgsz = int(crop_imgsz)
        self.max_rois = int(max_rois)
        self.full_pass = bool(full_pass)
        self.full_pass_imgsz = full_pass_imgsz
        self.nms_iou = float(nms_iou)
        self.full_pass_every = max(0, int(full_pass_every))
        self.pad_track_prior = int(pad_track_prior)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.min_show_score = float(max(0.0, min_show_score))
        self._track_priors: list[tuple[int, int]] = []

        if motion_detector is not None:
            self.motion = motion_detector
        else:
            self.motion = LogEventMotionDetector(
                thresh=motion_thresh,
                downscale=motion_downscale,
                min_area=motion_min_area,
                pad_px=motion_pad,
                min_side=max(64, motion_min_crop),
                max_side=motion_max_crop,
                persist_frames=motion_persist,
            )

        self.n_frames = 0
        self.n_calls = 0
        self.n_rois_run = 0
        self.n_track_tiles = 0
        self.n_event_raw = 0
        self.n_event_after_dedup = 0
        self._last_event_boxes: list[ActivityBox] = []
        self._last_track_tiles: list[_Tile] = []
        self._last_gate_vis: np.ndarray | None = None
        self._tile_cache: tuple[int, int, list[_Tile]] | None = None

    def set_track_priors(self, centers_xy) -> None:
        """Centers from last frame's tracks — same feed as ``SmartTiledYolo``."""
        self._track_priors = [(int(round(cx)), int(round(cy)))
                              for (cx, cy) in centers_xy]

    def get_gate_visualization(self) -> np.ndarray | None:
        return self._last_gate_vis

    def _tiles(self, W: int, H: int) -> list[_Tile]:
        key = (W, H)
        if self._tile_cache is None or self._tile_cache[:2] != key:
            self._tile_cache = (W, H, _slice(W, H, self.tile_size, self.tile_overlap))
        return self._tile_cache[2]

    def _track_prior_tiles(self, W: int, H: int) -> list[_Tile]:
        """Same must-run rule as ``SmartTiledYolo`` (track-prior gate only)."""
        chosen: list[_Tile] = []
        for t in self._tiles(W, H):
            for (cx, cy) in self._track_priors:
                if (t.x0 - self.pad_track_prior <= cx < t.x1 + self.pad_track_prior
                        and t.y0 - self.pad_track_prior <= cy < t.y1 + self.pad_track_prior):
                    chosen.append(t)
                    break
        return chosen

    @staticmethod
    def _tile_to_box(t: _Tile) -> ActivityBox:
        return ActivityBox(t.x0, t.y0, t.x1, t.y1, 1.0, source="track")

    @staticmethod
    def _filter_event_boxes(
        event_boxes: list[ActivityBox],
        track_tiles: list[_Tile],
        max_event: int,
    ) -> list[ActivityBox]:
        track_boxes = [EventDiscoveryDetector._tile_to_box(t) for t in track_tiles]
        extra: list[ActivityBox] = []
        for eb in event_boxes:
            if len(extra) >= max_event:
                break
            if any(_box_iou(eb, tb) > 0.45 for tb in track_boxes):
                continue
            extra.append(eb)
        return extra

    def _render_vis(
        self,
        frame: np.ndarray,
        event_boxes: list[ActivityBox],
        track_tiles: list[_Tile],
    ) -> np.ndarray:
        import cv2

        vis = (frame.astype(np.float32) * 0.25).astype(np.uint8)
        H, W = frame.shape[:2]
        delta = self.motion._last_delta
        if delta is not None:
            heat = np.abs(delta)
            heat = (255.0 * np.clip(heat / max(self.motion.thresh * 3.0, 1e-6), 0, 1)).astype(np.uint8)
            heat = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
            vis = cv2.addWeighted(vis, 0.5, cv2.applyColorMap(heat, cv2.COLORMAP_HOT), 0.5, 0)

        for t in track_tiles:
            cv2.rectangle(vis, (t.x0, t.y0), (t.x1 - 1, t.y1 - 1), (255, 200, 0), 3)
            cv2.putText(
                vis, "track-tile", (t.x0 + 4, t.y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2, cv2.LINE_AA,
            )
        vis_events = (
            [b for b in event_boxes if b.score >= self.min_show_score]
            if self.min_show_score > 0
            else event_boxes
        )
        for i, b in enumerate(vis_events):
            is_pred = b.source == "event_pred"
            color = (255, 80, 220) if is_pred else (0, 255, 255)
            thickness = 2 if is_pred else 3
            tag = f"pred{i}" if is_pred else f"evt{i}"
            cv2.rectangle(vis, (b.x1, b.y1), (b.x2 - 1, b.y2 - 1), color, thickness)
            cv2.putText(
                vis, tag, (b.x1 + 4, b.y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
            )
        nt, ne = len(track_tiles), len(vis_events)
        msg = f"full@640 + {nt} track tile(s) + {ne} event crop(s)"
        cv2.putText(vis, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(vis, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        extras: list[str] = []
        if hasattr(self.motion, "last_active_confirmed"):
            extras.append(f"trk={self.motion.last_active_confirmed}")
        if hasattr(self.motion, "last_hot_pct"):
            extras.append(f"hot={self.motion.last_hot_pct:.1f}%")
        if hasattr(self.motion, "last_ego_inliers"):
            extras.append(f"inl={self.motion.last_ego_inliers}")
            if not getattr(self.motion, "last_ego_reliable", True):
                extras.append("(ego skipped)")
        if extras:
            tag = "  ".join(extras)
            cv2.putText(vis, tag, (8, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(vis, tag, (8, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        return vis

    def _yolo_on_crop(
        self,
        crop: np.ndarray,
        x0: int,
        y0: int,
        use_conf: float | None,
        imgsz: int,
        *,
        yolo: Callable[..., np.ndarray] | None = None,
    ) -> np.ndarray | None:
        self.n_calls += 1
        self.n_rois_run += 1
        runner = yolo if yolo is not None else self.crop_yolo
        try:
            d = runner(crop, conf=use_conf, imgsz=imgsz)
        except TypeError:
            d = runner(crop)
        if d is None or len(d) == 0:
            return None
        d = np.asarray(d, dtype=float)
        if d.shape[1] == 5:
            d = np.concatenate([d, np.zeros((len(d), 1))], axis=1)
        d[:, 0] += x0
        d[:, 1] += y0
        d[:, 2] += x0
        d[:, 3] += y0
        return d

    def _batched_crops(
        self,
        items: list[tuple[np.ndarray, int, int]],
        use_conf: float | None,
        imgsz: int,
        runner,
    ) -> list[np.ndarray]:
        """Run all crops sharing one imgsz/runner in a single YOLO forward.

        Returns one (N, 6) array per input crop (already in global coords).
        Falls back to per-crop loop when the runner has no ``predict_batch``.
        """
        if not items:
            return []
        self.n_calls += 1
        self.n_rois_run += len(items)
        if hasattr(runner, "predict_batch"):
            results = runner.predict_batch(items, conf=use_conf, imgsz=imgsz)
            normalised: list[np.ndarray] = []
            for arr in results:
                if arr is None or len(arr) == 0:
                    continue
                a = np.asarray(arr, dtype=float)
                if a.shape[1] == 5:
                    a = np.concatenate([a, np.zeros((len(a), 1))], axis=1)
                normalised.append(a)
            return normalised
        out: list[np.ndarray] = []
        for crop, x0, y0 in items:
            d = self._yolo_on_crop(crop, x0, y0, use_conf, imgsz, yolo=runner)
            if d is not None:
                out.append(d)
            # _yolo_on_crop already incremented n_calls/n_rois_run; undo
            # the batch-level increment we did above so totals are correct.
            self.n_calls -= 1
            self.n_rois_run -= 1
        return out

    def __call__(self, frame: np.ndarray, conf: float | None = None) -> np.ndarray:
        self.n_frames += 1
        use_conf = self.discovery_conf if self.discovery_conf is not None else conf
        H, W = frame.shape[:2]

        event_boxes = self.motion.update(frame)
        self.n_event_raw = len(event_boxes)
        track_tiles = self._track_prior_tiles(W, H)
        self._last_track_tiles = track_tiles
        self.n_track_tiles = len(track_tiles)
        event_extra = self._filter_event_boxes(
            event_boxes, track_tiles, self.max_rois,
        )
        self.n_event_after_dedup = len(event_extra)
        self._last_event_boxes = event_extra
        self._last_gate_vis = self._render_vis(frame, event_extra, track_tiles)

        all_dets: list[np.ndarray] = []

        run_full = self.full_pass
        if not run_full and self.full_pass_every > 0:
            run_full = self.n_frames % self.full_pass_every == 0

        if run_full:
            self.n_calls += 1
            d = self.yolo(frame, conf=use_conf, imgsz=self.full_pass_imgsz)
            if d is not None and len(d):
                if d.shape[1] == 5:
                    d = np.concatenate([d, np.zeros((len(d), 1))], axis=1)
                all_dets.append(d.astype(float))

        # ----- track-prior tile crops (one batched YOLO call) -----
        tile_items: list[tuple[np.ndarray, int, int]] = []
        for t in track_tiles:
            crop = frame[t.y0:t.y1, t.x0:t.x1]
            if crop.size == 0:
                continue
            tile_items.append((crop, t.x0, t.y0))
        if tile_items:
            all_dets.extend(self._batched_crops(
                tile_items, use_conf, self.tile_size, self.crop_yolo,
            ))

        # ----- event-discovery crops (separate batch: may use a different
        # YOLO model and a different imgsz than the track tiles) -----
        event_items: list[tuple[np.ndarray, int, int]] = []
        for box in event_extra:
            crop = frame[box.y1:box.y2, box.x1:box.x2]
            if crop.size == 0:
                continue
            event_items.append((crop, box.x1, box.y1))
        if event_items:
            all_dets.extend(self._batched_crops(
                event_items, use_conf, self.crop_imgsz, self.event_crop_yolo,
            ))

        if not all_dets:
            return np.zeros((0, 6), dtype=float)
        return _nms(np.concatenate(all_dets, axis=0), iou_thresh=self.nms_iou)
