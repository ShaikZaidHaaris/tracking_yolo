"""End-to-end runner: YOLO -> IMM-BoT-SORT -> annotated mp4 + MOT txt.

Two modes:

    1. LIVE YOLO  (--weights ... --video ...)
       Loads an ultralytics YOLO model from a .pt file, runs inference per
       frame, and pipes detections into the tracker.

    2. PRE-COMPUTED DETS  (--detections-dir ... --video ...)
       Reads one .txt per frame (named NNNNNN.txt, six-digit zero-padded)
       in MOT-style 'x1 y1 x2 y2 score [class]' format. Useful when YOLO
       was run offline (e.g. on a more powerful machine).

Output:
    --out            annotated mp4
    --out-tracks     MOT-style tracks file:
                     frame_id, track_id, x1, y1, w, h, score, cls, p_CV, p_CT+, p_CT-

Usage:
    # live mode
    python run_video.py \\
        --weights /path/to/drone_yolo.pt \\
        --video   /path/to/footage.mp4 \\
        --out     out_tracked.mp4 \\
        --out-tracks tracks.txt \\
        --classes 0 \\
        --conf 0.25 \\
        --device mps

    # pre-computed mode
    python run_video.py \\
        --detections-dir my_yolo_dets/ \\
        --video footage.mp4 \\
        --out out_tracked.mp4 \\
        --out-tracks tracks.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trackers.imm_bot_sort import BoTSORT, BoTSORTArgs
from trackers.roi_feedback import ROIFeedback
from trackers.stitcher import TrackletStitcher
from trackers.tiled_inference import TiledYolo, SmartTiledYolo
from trackers.ensemble import EnsembleDetector
from trackers.event_discovery import EventDiscoveryDetector
from trackers.dvs_event_motion import DvsEventMotionDetector
from trackers.visual_descriptor import VisualDescriptor
from trackers.video_io import (
    ThreadedVideoReader, ThreadedVideoWriter,
    is_live_source, parse_video_source,
)


# ---------------------------------------------------------------------------
# Detection sources
# ---------------------------------------------------------------------------
class YoloSource:
    """Per-frame ultralytics YOLO inference.

    Supports any backend ultralytics can load: .pt (torch), .mlpackage /
    .mlmodel (CoreML / Apple Neural Engine), .onnx, .engine (TensorRT),
    .tflite, .pb, etc. CoreML routes to ANE automatically without
    `device=` (passing one breaks the ANE dispatch), so we strip it.

    On CUDA, ``half=True`` runs FP16 (2× memory, ~1.5-2× speed). For an
    RTX 4060 export weights with TensorRT once:

        yolo export model=best.pt format=engine half=True device=0 imgsz=640

    then pass ``--weights best.engine`` — Ultralytics auto-loads engines.

    Batched call (:meth:`predict_batch`) accepts a list of crops and runs
    them in **one** forward pass. This is the biggest single end-to-end
    win on a GPU: ~10 per-frame YOLO calls collapse to ~1.
    """

    def __init__(self, weights: str, conf: float, iou: float,
                 imgsz: int, device: str, classes: list[int] | None,
                 half: bool | None = None):
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as e:
            raise ImportError(
                "ultralytics not installed. Run:  pip install ultralytics"
            ) from e

        ext = os.path.splitext(weights)[1].lower()
        self.is_coreml = ext in {".mlpackage", ".mlmodel"}
        self.is_engine = ext == ".engine"
        # CoreML packages don't carry the YOLO task header so we have to tell it.
        load_kwargs = {"task": "detect"} if (self.is_coreml or self.is_engine) else {}
        # FP16: explicit None => auto-enable on CUDA, off elsewhere. Engines
        # bake precision in at export time; passing half=True is a no-op but
        # safe. CoreML / MPS leave the user-set value alone.
        is_cuda = isinstance(device, str) and device.lower().startswith("cuda")
        self.half = bool(half) if half is not None else is_cuda
        tag = ""
        if self.is_coreml:
            tag = " (CoreML/ANE auto-routes)"
        elif self.is_engine:
            tag = " (TensorRT .engine)"
        elif self.half:
            tag = " half=True"
        print(f"[YOLO] loading {weights} on device={device}{tag}")
        self.model = YOLO(weights, **load_kwargs)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        # CoreML doesn't accept `device=`; pass None instead.
        self.device = None if self.is_coreml else device
        self.classes = classes

    def __call__(self, frame: np.ndarray, conf: float | None = None,
                 imgsz: int | None = None) -> np.ndarray:
        """Single YOLO pass.

        `conf` and `imgsz` may be overridden per-call so that the same
        instance can serve both the global pass *and* the ROIFeedback
        rescue passes (which use a lower conf and a higher imgsz on the
        small zoomed-in crop).
        """
        imgsz_use = imgsz if imgsz is not None else self.imgsz
        kwargs = self._predict_kwargs(conf, imgsz_use)
        infer, sx, sy = self._maybe_preresize_for_mps(frame, imgsz_use)
        res = self.model.predict(infer, **kwargs)[0]
        return self._result_to_array(res, sx, sy)

    # ------------------------------------------------------------------
    # Batched inference — biggest single end-to-end speedup on GPU.
    # Accepts a list of crops; runs ONE forward and returns one array per
    # crop. Each array is already shifted into the global frame via the
    # matching (x0, y0) offset.
    #
    # Per-crop imgsz overrides are not supported (Ultralytics needs a
    # single imgsz per call); pass crops grouped by imgsz from the caller.
    # ------------------------------------------------------------------
    def predict_batch(
        self,
        items: list[tuple[np.ndarray, int, int]],
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> list[np.ndarray]:
        if not items:
            return []
        imgsz_use = imgsz if imgsz is not None else self.imgsz
        kwargs = self._predict_kwargs(conf, imgsz_use)

        if self.device is not None and str(self.device).lower().startswith("mps"):
            # MPS letterbox padding can balloon at HD; resize per-crop. The
            # 4GB allocator cap also makes large batches unsafe, so we just
            # loop here (still cheap because MPS pays single-call overhead).
            out: list[np.ndarray] = []
            for crop, x0, y0 in items:
                infer, sx, sy = self._maybe_preresize_for_mps(crop, imgsz_use)
                res = self.model.predict(infer, **kwargs)[0]
                arr = self._result_to_array(res, sx, sy)
                if len(arr):
                    arr[:, 0] += x0
                    arr[:, 1] += y0
                    arr[:, 2] += x0
                    arr[:, 3] += y0
                out.append(arr)
            return out

        crops = [it[0] for it in items]
        results = self.model.predict(crops, **kwargs)
        out = []
        for res, (_crop, x0, y0) in zip(results, items):
            arr = self._result_to_array(res, 1.0, 1.0)
            if len(arr):
                arr[:, 0] += x0
                arr[:, 1] += y0
                arr[:, 2] += x0
                arr[:, 3] += y0
            out.append(arr)
        return out

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _predict_kwargs(self, conf: float | None, imgsz_use: int) -> dict:
        kwargs = dict(
            conf=conf if conf is not None else self.conf,
            iou=self.iou,
            imgsz=imgsz_use,
            classes=self.classes,
            verbose=False,
        )
        if self.half and not self.is_coreml:
            kwargs["half"] = True
        if self.device is not None:
            kwargs["device"] = self.device
        return kwargs

    def _maybe_preresize_for_mps(
        self, frame: np.ndarray, imgsz_use: int,
    ) -> tuple[np.ndarray, float, float]:
        if self.device is None or not str(self.device).lower().startswith("mps"):
            return frame, 1.0, 1.0
        h, w = frame.shape[:2]
        ms = max(h, w)
        if ms <= imgsz_use:
            return frame, 1.0, 1.0
        scale = imgsz_use / ms
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        infer = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return infer, w / nw, h / nh

    @staticmethod
    def _result_to_array(res, sx: float, sy: float) -> np.ndarray:
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 6), dtype=float)
        xyxy = res.boxes.xyxy.cpu().numpy()
        if sx != 1.0 or sy != 1.0:
            xyxy[:, [0, 2]] *= sx
            xyxy[:, [1, 3]] *= sy
        scores = res.boxes.conf.cpu().numpy().reshape(-1, 1)
        clses = res.boxes.cls.cpu().numpy().reshape(-1, 1)
        return np.concatenate([xyxy, scores, clses], axis=1).astype(float)

    # ------------------------------------------------------------------
    # Optional warmup: first inference call jit-compiles kernels and
    # allocates workspace tensors. Doing this before the main loop keeps
    # the per-frame numbers honest.
    # ------------------------------------------------------------------
    def warmup(self, frame_shape: tuple[int, int, int] = (720, 1280, 3),
               n: int = 2) -> None:
        if n <= 0:
            return
        dummy = np.zeros(frame_shape, dtype=np.uint8)
        for _ in range(n):
            try:
                self(dummy)
            except Exception:
                return


class FileSource:
    """Per-frame detection .txt files (one per frame)."""

    def __init__(self, det_dir: str):
        self.det_dir = Path(det_dir)
        if not self.det_dir.is_dir():
            raise FileNotFoundError(f"detections dir not found: {det_dir}")
        self.frame_id = 0

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        self.frame_id += 1
        # Try a few common naming conventions in order.
        for name in (f"{self.frame_id:06d}.txt", f"{self.frame_id}.txt",
                     f"frame_{self.frame_id:06d}.txt"):
            p = self.det_dir / name
            if p.exists():
                rows = np.loadtxt(p, ndmin=2)
                if rows.size == 0:
                    return np.zeros((0, 6), dtype=float)
                # Pad missing class column.
                if rows.shape[1] == 5:
                    rows = np.concatenate(
                        [rows, np.zeros((len(rows), 1))], axis=1
                    )
                return rows.astype(float)
        return np.zeros((0, 6), dtype=float)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def _color_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic vivid color per track id (BGR)."""
    rng = np.random.default_rng(track_id * 9973 + 17)
    h = float(rng.integers(0, 180))
    hsv = np.uint8([[[h, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_track(frame: np.ndarray, track) -> None:
    """Draw bbox, id, score, and a 3-segment IMM mode-prob bar.

    All coordinates are clipped to the frame canvas. Some video codecs
    (notably mp4v on macOS) enter an unrecoverable error state when the
    drawing layer produces frames with degenerate or out-of-bounds
    polygons, so the clipping here is load-bearing, not cosmetic.
    """
    H, W = frame.shape[:2]

    def _clip_x(v: int) -> int: return int(max(0, min(W - 1, v)))
    def _clip_y(v: int) -> int: return int(max(0, min(H - 1, v)))

    x1, y1, x2, y2 = (int(v) for v in track.tlbr)
    x1, x2 = _clip_x(x1), _clip_x(x2)
    y1, y2 = _clip_y(y1), _clip_y(y2)
    if x2 <= x1 or y2 <= y1:
        return  # nothing sane to draw
    color = _color_for_id(track.track_id)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"ID {track.track_id}  s={track.score:.2f}"
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    label_y_top = _clip_y(y1 - lh - 6)
    label_y_bot = _clip_y(y1)
    label_x_right = _clip_x(x1 + lw + 6)
    if label_y_bot > label_y_top and label_x_right > x1:
        cv2.rectangle(frame, (x1, label_y_top),
                      (label_x_right, label_y_bot), color, -1)
        cv2.putText(frame, label, (x1 + 3, max(label_y_bot - 4, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # IMM mode-probability bar: |==CV==|=CT+=|=CT-=|
    bar_w = max(120, x2 - x1)
    bar_h = 6
    bx1 = _clip_x(x1)
    by1 = _clip_y(y2 + 4)
    bx2 = _clip_x(bx1 + bar_w)
    by2 = _clip_y(by1 + bar_h)
    if bx2 <= bx1 or by2 <= by1:
        return
    p = track.mode_probs
    seg1 = int(bar_w * float(p[0]))
    seg2 = int(bar_w * float(p[0] + p[1]))
    cv2.rectangle(frame, (bx1, by1),
                  (_clip_x(bx1 + seg1), by2), (90, 200, 90), -1)        # CV  green
    cv2.rectangle(frame, (_clip_x(bx1 + seg1), by1),
                  (_clip_x(bx1 + seg2), by2), (90, 90, 230), -1)        # CT+ red-ish
    cv2.rectangle(frame, (_clip_x(bx1 + seg2), by1),
                  (bx2, by2), (230, 160, 50), -1)                       # CT- blue-ish
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (40, 40, 40), 1)


def overlay_hud(frame: np.ndarray, frame_id: int, n_tracks: int,
                fps_inst: float, fps_avg: float) -> None:
    h = frame.shape[0]
    txt = f"frame {frame_id}   tracks {n_tracks}   inst {fps_inst:5.1f} fps   avg {fps_avg:5.1f} fps"
    cv2.putText(frame, txt, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, txt, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    legend = "IMM mode bar:  CV (green)  |  CT+ (red)  |  CT- (blue)"
    cv2.putText(frame, legend, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, legend, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Video writer helpers
# ---------------------------------------------------------------------------
def _open_robust_video_writer(out_path: str, fps: float,
                              size_wh: tuple[int, int]
                              ) -> tuple[cv2.VideoWriter, str]:
    """Try several codecs in order of robustness on the current platform.

    Order:
      1) avc1 / H.264 (.mp4)          -- safe everywhere, plays in QuickTime
      2) mp4v        (.mp4)           -- legacy; unstable on macOS opencv
      3) XVID        (.avi)           -- always works, plays in VLC

    Returns (writer, path_actually_written).
    """
    p = Path(out_path)
    candidates = [
        ("avc1", str(p.with_suffix(".mp4"))),
        ("mp4v", str(p.with_suffix(".mp4"))),
        ("XVID", str(p.with_suffix(".avi"))),
    ]
    last_err: str | None = None
    for codec, target in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        w = cv2.VideoWriter(target, fourcc, float(fps), size_wh)
        if w.isOpened():
            print(f"[video-out] using codec={codec}  path={target}")
            return w, target
        last_err = f"could not open writer with codec={codec} for {target}"
    raise RuntimeError(
        f"none of the codecs (avc1, mp4v, XVID) opened a writer. "
        f"Last error: {last_err}"
    )


def _safe_write(writer: cv2.VideoWriter, frame: np.ndarray,
                expected_hw: tuple[int, int]) -> None:
    """Sanitize the frame before handing it to the FFmpeg encoder.

    Some encoders (esp. mp4v on macOS) start rejecting frames if the
    backing ndarray is non-contiguous, has the wrong dtype, or has a
    shape that drifts from the writer's initial size. We force all three
    invariants here defensively. Reshape never silently crops; if the
    frame size genuinely changed mid-stream we resize instead of corrupt.
    """
    eh, ew = expected_hw
    if frame.ndim != 3 or frame.shape[2] != 3:
        return  # silently drop -- shouldn't happen
    if frame.shape[0] != eh or frame.shape[1] != ew:
        frame = cv2.resize(frame, (ew, eh))
    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8)
    if not frame.flags["C_CONTIGUOUS"]:
        frame = np.ascontiguousarray(frame)
    writer.write(frame)


# ---------------------------------------------------------------------------
# MPS safety (Apple Metal has a ~4 GiB single-allocation cap)
# ---------------------------------------------------------------------------
_MPS_MAX_IMGSZ = 640


def _is_mps(device: str | None) -> bool:
    return device is not None and str(device).lower().startswith("mps")


def _resolve_yolo_device(args: argparse.Namespace, width: int, height: int) -> str:
    """Pick YOLO backend device; avoid MPS abort on typical HD .pt models."""
    if args.yolo_device is not None:
        yolo_device = args.yolo_device
    elif _is_mps(args.device):
        # Ultralytics + MPS hits a hard ~4 GiB NDArray cap on many 720p+ runs.
        print("[warn] --device mps: YOLO runs on cpu (stable). "
              "Tracker/CMC are not GPU-bound. Pass --yolo-device mps to override.")
        yolo_device = "cpu"
    else:
        yolo_device = args.device

    if not _is_mps(yolo_device):
        return yolo_device

    cap = _MPS_MAX_IMGSZ
    if max(width, height) > 1920:
        cap = min(cap, 512)
    for attr, flag in (("imgsz", "--imgsz"), ("roi_imgsz", "--roi-imgsz"),
                       ("event_imgsz", "--event-imgsz")):
        v = getattr(args, attr)
        if v > cap:
            print(f"[warn] MPS: capping {flag} {v} -> {cap} "
                  f"(4GB NDArray limit)")
            setattr(args, attr, cap)
    return yolo_device


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None,
                    help="input video path, camera index (e.g. '0'), or "
                         "RTSP/HTTP URL. If omitted, --camera is required.")
    ap.add_argument("--camera", type=int, default=None,
                    help="laptop camera / USB camera index (alias for "
                         "--video <N>). Use 0 for the built-in webcam.")
    ap.add_argument("--live", default="auto",
                    choices=["auto", "on", "off"],
                    help="live-stream mode: drop frames if YOLO falls "
                         "behind, never EOF. 'auto' = on for cameras/URLs.")
    ap.add_argument("--camera-width", type=int, default=0,
                    help="request capture width from the camera (0 = leave alone)")
    ap.add_argument("--camera-height", type=int, default=0,
                    help="request capture height from the camera")
    ap.add_argument("--camera-fps", type=float, default=0.0,
                    help="request capture fps from the camera")
    ap.add_argument("--no-record", action="store_true",
                    help="live mode: don't write the annotated mp4 (display only)")
    ap.add_argument("--out", default="out_tracked.mp4", help="annotated mp4 path")
    ap.add_argument("--out-tracks", default="tracks.txt",
                    help="MOT-style tracks file (frame,id,x1,y1,w,h,score,cls,p_cv,p_ctp,p_ctn)")

    # YOLO mode
    ap.add_argument("--weights", default=None,
                    help="ultralytics YOLO .pt weights (live mode)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="mps",
                    help="cpu / mps (Apple Silicon) / cuda:0 / 0,1...")
    ap.add_argument("--yolo-device", default=None,
                    help="YOLO-only device. Default: cpu when --device is mps "
                         "(Metal 4GB limit); else same as --device.")
    ap.add_argument("--classes", type=int, nargs="*", default=None,
                    help="YOLO class indices to keep (e.g. --classes 0 4)")

    # Pre-computed dets mode
    ap.add_argument("--detections-dir", default=None,
                    help="directory of per-frame .txt files (offline mode)")

    # Tracker
    ap.add_argument("--track-high-thresh", type=float, default=0.5)
    ap.add_argument("--track-low-thresh", type=float, default=0.1)
    ap.add_argument("--new-track-thresh", type=float, default=0.6)
    ap.add_argument("--match-thresh", type=float, default=0.8)
    ap.add_argument("--track-buffer", type=int, default=30)
    ap.add_argument("--cmc", default="sparseOptFlow",
                    choices=["sparseOptFlow", "robust_fb", "ecc", "orb", "none"])
    ap.add_argument("--imm-omega", type=float, default=0.10,
                    help="rad/frame turn rate for the CT modes")
    ap.add_argument("--lost-inflation", type=float, default=0.08,
                    help="bbox inflation per Lost frame (0 disables)")
    ap.add_argument("--lost-match-thresh", type=float, default=0.95,
                    help="cost gate when any track is in Lost state")

    # ROI feedback (closed-loop YOLO rescue)
    ap.add_argument("--roi-feedback", action="store_true",
                    help="enable per-Lost-track YOLO rescue passes")
    ap.add_argument("--roi-conf", type=float, default=0.05)
    ap.add_argument("--roi-imgsz", type=int, default=640)
    ap.add_argument("--roi-max", type=int, default=6,
                    help="cap on ROIs per frame")
    ap.add_argument("--roi-min-size", type=int, default=256)
    ap.add_argument("--roi-max-size", type=int, default=512)
    ap.add_argument("--roi-include-tracked", action="store_true",
                    help="also rescue currently-Tracked tracks (more aggressive)")

    # SAHI-style tiled inference
    ap.add_argument("--tiled", action="store_true",
                    help="enable SAHI-style tiled YOLO inference for tiny targets")
    ap.add_argument("--tile-size", type=int, default=640)
    ap.add_argument("--tile-overlap", type=float, default=0.2,
                    help="fractional tile overlap (0.0-0.95)")
    ap.add_argument("--tile-nms-iou", type=float, default=0.5)
    ap.add_argument("--tile-no-full-pass", action="store_true",
                    help="skip the additional full-frame downscaled pass")
    ap.add_argument("--tile-skip-every", type=int, default=0,
                    help="run tiles only every N+1 frames (0 = every frame)")

    # Multi-scale + TTA detector ensemble (WBF merge)
    ap.add_argument("--ensemble", action="store_true",
                    help="run YOLO at multiple scales and (optionally) hflip; "
                         "merge with Weighted Box Fusion. Higher accuracy, "
                         "K-fold inference cost. Ignored on MPS unless "
                         "--ensemble-on-mps (Metal 4GB allocator limit).")
    ap.add_argument("--ensemble-on-mps", action="store_true",
                    help="allow --ensemble on Apple MPS (may abort; prefer "
                         "--yolo-device cpu --ensemble instead).")
    ap.add_argument("--ensemble-scales", type=str, default="640,1024",
                    help="comma-separated imgsz values (e.g. '640,1024,1280')")
    ap.add_argument("--ensemble-tta-hflip", action="store_true",
                    help="add a horizontally-flipped pass at each scale")
    ap.add_argument("--ensemble-iou", type=float, default=0.55,
                    help="WBF clustering IoU")
    ap.add_argument("--ensemble-skip-thr", type=float, default=0.0,
                    help="drop input boxes below this score before fusion")
    ap.add_argument("--ensemble-conf-type", type=str, default="avg",
                    choices=("avg", "max"),
                    help="WBF score combiner")
    ap.add_argument("--no-ensemble-on-crops", action="store_true",
                    help="big speedup + MPS stability: keep --ensemble on the "
                         "full-frame pass only; event crops and smart-tiled "
                         "tile passes use raw single-shot YOLO.")
    # Dedicated detector for event-discovery crops (DVS feed). Lets you A/B
    # test an event-specialised model against the main full-frame detector
    # without changing anything else in the pipeline.
    ap.add_argument("--event-weights", default=None,
                    help="separate YOLO weights for event-discovery crops "
                         "(e.g. yolo26s_b64_sgd-2/weights/best.pt). "
                         "If unset, event crops reuse the main --weights model.")
    ap.add_argument("--event-yolo-device", default=None,
                    help="device for --event-weights (defaults to --device)")
    ap.add_argument("--event-yolo-iou", type=float, default=None,
                    help="IoU NMS threshold for the event-feed YOLO "
                         "(defaults to --iou)")

    # Smart tiled inference (motion + track-prior + periodic gating)
    ap.add_argument("--smart-tiled", action="store_true",
                    help="motion + track-prior + periodic-refresh gated tiling "
                         "(implies --tiled). Skips empty-sky tiles -> 3-4x faster, "
                         "no recall loss vs --tiled.")
    ap.add_argument("--motion-thresh", type=int, default=15,
                    help="absdiff threshold (0-255) for the motion gate")
    ap.add_argument("--motion-downscale", type=int, default=6,
                    help="compute motion mask at 1/N resolution (default 6)")
    ap.add_argument("--refresh-every", type=int, default=10,
                    help="force-refresh each tile every N frames as a safety net")
    ap.add_argument("--track-prior-pad", type=int, default=32,
                    help="px padding around track centers when computing must-run tiles")

    # Log-luminance event mimic → YOLO discovery crops only
    ap.add_argument("--event-discovery", action="store_true",
                    help="run YOLO on square crops where |Δlog(luma)| exceeds "
                         "threshold (event-camera mimic); uses --ensemble on each crop")
    ap.add_argument("--event-no-full-pass", action="store_true",
                    help="with --event-discovery: skip the usual full-frame "
                         "640 downscaled pass (crops only; not recommended)")
    ap.add_argument("--event-thresh", type=float, default=0.12,
                    help="|log(I_t)-log(I_{t-1})| threshold (0.08–0.20 typical)")
    ap.add_argument("--event-downscale", type=int, default=4,
                    help="compute activity mask at 1/N resolution")
    ap.add_argument("--event-min-area", type=int, default=12,
                    help="min connected-component area (downscaled pixels)")
    ap.add_argument("--event-pad", type=int, default=24,
                    help="px pad around activity blob before square crop")
    ap.add_argument("--event-min-crop", type=int, default=256,
                    help="minimum square crop side sent to YOLO")
    ap.add_argument("--event-max-crop", type=int, default=640,
                    help="maximum square crop side sent to YOLO")
    ap.add_argument("--event-max-rois", type=int, default=8,
                    help="max activity crops per frame")
    ap.add_argument("--event-persist", type=int, default=1,
                    help="OR activity over the last K frame-pairs (1=no temporal gate)")
    ap.add_argument("--event-imgsz", type=int, default=640,
                    help="YOLO imgsz for discovery crops")
    ap.add_argument("--event-conf", type=float, default=None,
                    help="conf on discovery crops (default: --conf)")
    ap.add_argument("--event-full-every", type=int, default=0,
                    help="with --event-no-full-pass: also run full-frame every N frames")
    ap.add_argument("--event-min-show-score", type=float, default=3.0,
                    help="motion-gate viz: only draw event boxes with score ≥ "
                         "this (default 3; 0 = show all)")

    # DVS-style motion detector (port of live_esim_webcam.py --clean-preset).
    # Adds homography ego-comp + leaky baseline + hot-pixel + persistent blob
    # tracker → only confirmed *moving* clumps become crop candidates.
    ap.add_argument("--dvs-motion", action="store_true",
                    help="use DVS clean-preset motion detector instead of "
                         "the basic |Δlog(luma)| one (requires --event-discovery)")
    ap.add_argument("--dvs-thresh", type=float, default=0.18,
                    help="DVS contrast threshold θ on log brightness (typ. 0.15–0.25)")
    ap.add_argument("--dvs-downscale", type=int, default=2,
                    help="run DVS pipeline at 1/N resolution (1=full, 2=half, 4=quarter)")
    ap.add_argument("--dvs-blur-sigma", type=float, default=0.8,
                    help="Gaussian σ on gray before log (kills grain)")
    ap.add_argument("--dvs-baseline-leak", type=float, default=0.08,
                    help="leaky baseline α: baseline += α*(cur-baseline)")
    ap.add_argument("--dvs-no-ego", action="store_true",
                    help="disable homography ego-motion compensation")
    ap.add_argument("--dvs-hot-pixel-rate", type=float, default=0.25,
                    help="mask pixels firing > this fraction of the time")
    ap.add_argument("--dvs-hot-pixel-alpha", type=float, default=0.015,
                    help="firing-rate EMA α (lower = longer memory, ~1/α frames)")
    ap.add_argument("--dvs-refractory-ms", type=float, default=2.0,
                    help="per-pixel cooldown after firing (ms)")
    ap.add_argument("--dvs-ba-window-ms", type=float, default=10.0,
                    help="background-activity cluster window (ms; 0 = off)")
    ap.add_argument("--dvs-track-min-age", type=int, default=3,
                    help="frames a blob must survive before being kept")
    ap.add_argument("--dvs-track-min-disp", type=float, default=4.0,
                    help="total displacement (px) before blob is 'moving'")
    ap.add_argument("--dvs-track-assoc-px", type=float, default=40.0,
                    help="max centroid jump per frame for blob association")
    ap.add_argument("--dvs-track-min-area", type=int, default=3,
                    help="min blob area in DVS-resolution pixels")
    ap.add_argument("--dvs-track-max-area-frac", type=float, default=0.04,
                    help="reject confirmed blobs covering more than this "
                         "fraction of the (downscaled) frame — drones are "
                         "tiny; large blobs are parallax / wall residuals "
                         "from ego-motion compensation failures")
    ap.add_argument("--dvs-area-penalty-px2", type=float, default=600.0,
                    help="blob area (detector px) at which the area factor "
                         "drops to e^-1 in the score. Lower = stricter bias "
                         "toward small drone-sized blobs; 0 disables.")
    # Direction coherence: smooth motion (drone) vs back-and-forth flicker.
    ap.add_argument("--dvs-disp-decay", type=float, default=0.85,
                    help="decay β for the displacement-vector / path-length "
                         "pair used to compute coherence (~7-frame window "
                         "at 0.85)")
    ap.add_argument("--dvs-coherence-weight", type=float, default=4.0,
                    help="how strongly direction persistence boosts an "
                         "event's score (drone ≈1.0 → big boost; flicker "
                         "≈0.1–0.2 → barely affected). 0 disables.")
    ap.add_argument("--dvs-coherence-exp", type=float, default=2.0,
                    help="nonlinearity on coherence (>1 means only nearly-"
                         "perfectly smooth motion gets the full boost)")
    ap.add_argument("--dvs-predictive-min-coherence", type=float, default=0.5,
                    help="min coherence to emit predictive lookahead crops "
                         "— flickers never get predictives")
    ap.add_argument("--dvs-velocity-coherence-gate", type=float, default=2.0,
                    help="velocity boost uses coh_speed * coherence^gate — "
                         "fast but incoherent flicker gets almost no speed bonus")
    ap.add_argument("--dvs-jitter-penalty-weight", type=float, default=4.0,
                    help="penalise EMA speed ≫ coherent speed (ping-pong "
                         "flicker). 0 disables; 4 ≈ 0.02× score at jitter=1")
    ap.add_argument("--dvs-score-attack-alpha", type=float, default=0.55,
                    help="how fast ranking speed/coherence rise on "
                         "acceleration (0.55 = responsive)")
    ap.add_argument("--dvs-score-release-decay", type=float, default=0.93,
                    help="per-frame decay when falling from a high peak "
                         "(0.93 ≈ holds ~70%% after 10 frames of slowdown)")
    ap.add_argument("--dvs-score-slow-drop-min-speed", type=float, default=1.5,
                    help="only slow-release speed when peak was above this "
                         "(detector px/frame); flickers never held")
    ap.add_argument("--dvs-score-slow-drop-min-coherence", type=float, default=0.35,
                    help="only slow-release coherence when peak was above this")
    # Velocity-aware scoring + predictive crops: bias the per-frame ROI budget
    # toward clumps that are *actually moving*, plus emit lookahead crops for
    # the fast ones (where the drone will be in 1-3 frames).
    ap.add_argument("--dvs-velocity-weight", type=float, default=2.5,
                    help="how strongly speed boosts an event's score "
                         "(0 = ignore speed; 2.5 = a fast drone outranks "
                         "a near-stationary flicker ~3.5x for the ROI budget)")
    ap.add_argument("--dvs-velocity-scale-px", type=float, default=4.0,
                    help="px/frame at which speed weighting saturates "
                         "(full-resolution)")
    ap.add_argument("--dvs-predictive-min-speed", type=float, default=1.5,
                    help="min px/frame speed (full-res) to emit lookahead crops")
    ap.add_argument("--dvs-predictive-lookahead", type=float, default=3.0,
                    help="frames ahead to predict the drone's position")
    ap.add_argument("--dvs-max-predictive-crops", type=int, default=2,
                    help="max extra predictive crops per moving track (0 disables)")
    ap.add_argument("--dvs-fast-crop-scale", type=float, default=1.4,
                    help="enlarge crop by up to this factor for fast movers "
                         "(motion-blur margin)")

    # Learn-free visual descriptor (HSV + Hu moments + edge orient + shape)
    ap.add_argument("--visual-reid", action="store_true",
                    help="enable per-detection appearance descriptor for "
                         "ID-switch reduction (no training needed)")
    ap.add_argument("--desc-lambda", type=float, default=0.25,
                    help="weight of descriptor cost in matching (0=disabled, 1=sole)")
    ap.add_argument("--desc-max-cost", type=float, default=0.6,
                    help="cap on descriptor cost contribution; prevents "
                         "noisy single-frame appearance from vetoing IoU matches")
    ap.add_argument("--desc-min-pixels", type=int, default=256,
                    help="below this crop area (px), descriptor falls back "
                         "to wildcard (neutral) -> match becomes pure IoU")

    # Tracklet stitcher
    ap.add_argument("--stitcher", action="store_true",
                    help="enable long-term tracklet stitcher")
    ap.add_argument("--stitch-seconds", type=float, default=5.0,
                    help="how long to remember removed tracks")
    ap.add_argument("--stitch-maha", type=float, default=12.59,
                    help="max squared Mahalanobis for stitch (4 dof chi-sq)")

    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--show", action="store_true",
                    help="open a live cv2.imshow window")
    ap.add_argument("--show-motion", action="store_true",
                    help="second window: smart-tile motion mask + tile gate map "
                         "(requires --smart-tiled; auto-on when --show is used)")

    # ---- Performance ----
    ap.add_argument("--half", default="auto",
                    choices=["auto", "on", "off"],
                    help="FP16 inference. 'auto' = on for CUDA, off elsewhere. "
                         "Ignored for .engine (precision baked in) and CoreML.")
    ap.add_argument("--warmup", type=int, default=3,
                    help="dummy YOLO forwards before the main loop "
                         "(allocates CUDA workspace + JITs kernels)")
    ap.add_argument("--threaded-io", default="auto",
                    choices=["auto", "on", "off"],
                    help="overlap video decode/encode with detection in "
                         "background threads. 'auto' = on unless --show.")
    ap.add_argument("--io-queue", type=int, default=8,
                    help="threaded reader/writer queue depth (frames)")
    ap.add_argument("--benchmark", action="store_true",
                    help="headless: disables --show, --show-motion, the HUD "
                         "draw, and forces threaded I/O. Use for measuring "
                         "raw end-to-end fps.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    # --benchmark = headless, fast — force-off all viewer overhead, force-on
    # threaded I/O. Useful for measuring true end-to-end fps.
    if args.benchmark:
        args.show = False
        args.show_motion = False
        if args.threaded_io == "auto":
            args.threaded_io = "on"

    # ---- resolve input source (file / camera / URL) ----
    if args.camera is not None:
        source = args.camera
    elif args.video is not None:
        source = parse_video_source(args.video)
    else:
        raise SystemExit("provide either --video or --camera")

    live_mode = (args.live == "on") or (
        args.live == "auto" and is_live_source(source)
    )
    if live_mode and not args.show:
        # A live feed with no window is almost never what you want.
        # Auto-enable the viewer; user can pass --benchmark for headless.
        if not args.benchmark:
            args.show = True

    # Probe metadata once before opening the real reader.
    probe = cv2.VideoCapture(source)
    if not probe.isOpened():
        raise FileNotFoundError(f"could not open source: {source}")
    if args.camera_width > 0:
        probe.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    if args.camera_height > 0:
        probe.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    if args.camera_fps > 0:
        probe.set(cv2.CAP_PROP_FPS, args.camera_fps)
    fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    # First-frame nudge: cameras sometimes report 0x0 until the first read.
    if (width <= 0 or height <= 0):
        ok, frame = probe.read()
        if ok:
            height, width = frame.shape[:2]
    probe.release()
    src_tag = f"camera #{source}" if isinstance(source, int) else str(source)
    if live_mode:
        print(f"[video] LIVE {src_tag}  {width}x{height} @ {fps:.2f} fps")
    else:
        print(f"[video] {src_tag}  {width}x{height} @ {fps:.2f} fps, {total} frames")

    yolo_device = _resolve_yolo_device(args, width, height)

    # --threaded-io = auto => on for live; on for files unless --show is set
    # (so cv2 window stays responsive on the main thread).
    if live_mode:
        use_threaded_io = args.threaded_io != "off"
    else:
        use_threaded_io = args.threaded_io == "on" or (
            args.threaded_io == "auto" and not args.show and not args.show_motion
        )

    # ---- detection source ----
    if args.weights:
        half_flag = None
        if args.half == "on":
            half_flag = True
        elif args.half == "off":
            half_flag = False
        # else 'auto' => None => YoloSource picks based on device (CUDA only)
        yolo_source = YoloSource(
            args.weights, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
            device=yolo_device, classes=args.classes, half=half_flag,
        )
        if args.warmup > 0:
            yolo_source.warmup((height, width, 3), n=args.warmup)
            print(f"[YOLO] warmup x{args.warmup} done")
        # Wrap with ensemble first so every YOLO call (tile or full) goes
        # through multi-scale + TTA + WBF fusion. ROI feedback intentionally
        # uses the *raw* yolo_source (no ensemble) -- crops are tiny and
        # ensemble there would balloon cost without much gain.
        if args.ensemble and _is_mps(yolo_device) and not args.ensemble_on_mps:
            print("[warn] MPS: --ensemble disabled (Metal 4GB NDArray limit). "
                  "Omit --ensemble on Mac, or use "
                  "--yolo-device cpu --ensemble for multi-scale.")
            args.ensemble = False
        if args.ensemble:
            scales = tuple(int(s) for s in args.ensemble_scales.split(",") if s.strip())
            if not scales:
                raise SystemExit("--ensemble-scales must list at least one imgsz")
            # MPS has a hard 4GB allocation limit for some temporary NDArrays
            # (MetalPerformanceShaders). Higher imgsz values can exceed this
            # limit on 720p+ frames and crash the process. Cap scales in that
            # configuration instead of failing at runtime.
            if _is_mps(yolo_device) and any(s > 640 for s in scales):
                print(f"[warn] MPS can crash at imgsz>640 (4GB NDArray limit). "
                      f"Capping --ensemble-scales {scales} -> (640,). "
                      f"Use --device cpu/cuda for 1024+.")
                scales = (640,)
            # CoreML exports are compiled for a single square input size (e.g. 640).
            if yolo_source.is_coreml and scales != (args.imgsz,):
                print(f"[warn] CoreML .mlpackage only supports imgsz={args.imgsz}; "
                      f"ignoring --ensemble-scales {scales}")
                scales = (args.imgsz,)
            inner_yolo = EnsembleDetector(
                yolo=yolo_source,
                scales=scales,
                tta_hflip=args.ensemble_tta_hflip,
                iou_thresh=args.ensemble_iou,
                skip_box_thresh=args.ensemble_skip_thr,
                conf_type=args.ensemble_conf_type,
            )
            print(f"[ensemble] enabled: scales={scales}  "
                  f"tta_hflip={args.ensemble_tta_hflip}  "
                  f"wbf_iou={args.ensemble_iou}  "
                  f"passes/frame_or_tile={inner_yolo.num_passes}")
        else:
            inner_yolo = yolo_source

        if args.event_discovery:
            if args.smart_tiled or args.tiled:
                print("[warn] --event-discovery replaces smart/tiled detection "
                      "(tracker + ROI still active)")
            full_pass = not args.event_no_full_pass
            motion_backend = None
            if args.dvs_motion:
                motion_backend = DvsEventMotionDetector(
                    thresh=args.dvs_thresh,
                    downscale=args.dvs_downscale,
                    pad_px=args.event_pad,
                    min_side=max(64, args.event_min_crop),
                    max_side=args.event_max_crop,
                    blur_sigma=args.dvs_blur_sigma,
                    baseline_leak=args.dvs_baseline_leak,
                    use_ego=not args.dvs_no_ego,
                    hot_pixel=True,
                    hot_pixel_rate=args.dvs_hot_pixel_rate,
                    hot_pixel_alpha=args.dvs_hot_pixel_alpha,
                    refractory_ms=args.dvs_refractory_ms,
                    ba_window_ms=args.dvs_ba_window_ms,
                    source_fps=fps,
                    track_min_age=args.dvs_track_min_age,
                    track_min_disp=args.dvs_track_min_disp,
                    track_assoc_px=args.dvs_track_assoc_px,
                    track_min_area=args.dvs_track_min_area,
                    track_max_area_frac=args.dvs_track_max_area_frac,
                    track_disp_decay=args.dvs_disp_decay,
                    velocity_weight=args.dvs_velocity_weight,
                    velocity_scale_px=args.dvs_velocity_scale_px,
                    predictive_min_speed=args.dvs_predictive_min_speed,
                    predictive_lookahead_frames=args.dvs_predictive_lookahead,
                    max_predictive_crops=args.dvs_max_predictive_crops,
                    fast_crop_scale=args.dvs_fast_crop_scale,
                    area_penalty_px2=args.dvs_area_penalty_px2,
                    coherence_weight=args.dvs_coherence_weight,
                    coherence_exp=args.dvs_coherence_exp,
                    predictive_min_coherence=args.dvs_predictive_min_coherence,
                    velocity_coherence_gate=args.dvs_velocity_coherence_gate,
                    jitter_penalty_weight=args.dvs_jitter_penalty_weight,
                    score_attack_alpha=args.dvs_score_attack_alpha,
                    score_release_decay=args.dvs_score_release_decay,
                    score_slow_drop_min_speed=args.dvs_score_slow_drop_min_speed,
                    score_slow_drop_min_coherence=args.dvs_score_slow_drop_min_coherence,
                )
            crop_yolo = (yolo_source
                         if (args.ensemble and args.no_ensemble_on_crops)
                         else inner_yolo)
            if args.ensemble and args.no_ensemble_on_crops:
                print("[ensemble] full-frame only; crops use raw single-shot YOLO "
                      "(--no-ensemble-on-crops)")
            event_crop_yolo = None
            if args.event_weights:
                event_yolo_source = YoloSource(
                    args.event_weights,
                    conf=(args.event_conf if args.event_conf is not None else args.conf),
                    iou=(args.event_yolo_iou if args.event_yolo_iou is not None else args.iou),
                    imgsz=args.event_imgsz,
                    device=(args.event_yolo_device if args.event_yolo_device is not None
                            else yolo_device),
                    classes=args.classes,
                )
                event_crop_yolo = event_yolo_source
                print(f"[event-yolo] dedicated event-feed model: {args.event_weights} "
                      f"imgsz={args.event_imgsz} "
                      f"conf={args.event_conf if args.event_conf is not None else args.conf}")
            det_source = EventDiscoveryDetector(
                inner_yolo,
                discovery_conf=args.event_conf,
                crop_imgsz=args.event_imgsz,
                max_rois=args.event_max_rois,
                full_pass=full_pass,
                full_pass_imgsz=args.imgsz,
                nms_iou=args.tile_nms_iou,
                motion_thresh=args.event_thresh,
                motion_downscale=args.event_downscale,
                motion_min_area=args.event_min_area,
                motion_pad=args.event_pad,
                motion_min_crop=args.event_min_crop,
                motion_max_crop=args.event_max_crop,
                motion_persist=args.event_persist,
                motion_detector=motion_backend,
                full_pass_every=args.event_full_every,
                pad_track_prior=args.track_prior_pad,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
                min_show_score=args.event_min_show_score,
                crop_yolo=crop_yolo,
                event_crop_yolo=event_crop_yolo,
            )
            if args.dvs_motion:
                print(f"[event-discovery] DVS motion ON  "
                      f"θ={args.dvs_thresh}  ds={args.dvs_downscale}  "
                      f"blur_σ={args.dvs_blur_sigma}  leak={args.dvs_baseline_leak}  "
                      f"ego={'homog' if not args.dvs_no_ego else 'off'}  "
                      f"hot(rate={args.dvs_hot_pixel_rate},α={args.dvs_hot_pixel_alpha})  "
                      f"trk(age≥{args.dvs_track_min_age}, disp≥{args.dvs_track_min_disp}px)")
            print(f"[event-discovery] full-frame@{args.imgsz} + "
                  f"track-prior tiles {args.tile_size}px overlap={args.tile_overlap} "
                  f"pad={args.track_prior_pad} + "
                  f"event crops max={args.event_max_rois}")
            mode = "yolo+event-discovery" + ("+dvs" if args.dvs_motion else "")
        elif args.smart_tiled or args.tiled:
            tile_yolo = None
            if args.ensemble and args.no_ensemble_on_crops:
                tile_yolo = yolo_source
                print("[ensemble] full-frame only; smart-tile passes use raw "
                      "single-shot YOLO (--no-ensemble-on-crops)")
            elif (_is_mps(yolo_device) and args.ensemble
                  and (args.smart_tiled or args.tiled)):
                tile_yolo = yolo_source
                print("[warn] MPS: smart-tile passes use raw YOLO (not ensemble) "
                      "to avoid 4GB allocator aborts. Pass "
                      "--no-ensemble-on-crops to silence this.")
            tiled_kwargs = dict(
                yolo=inner_yolo,
                tile_yolo=tile_yolo,
                tile=args.tile_size,
                overlap=args.tile_overlap,
                nms_iou=args.tile_nms_iou,
                full_pass=not args.tile_no_full_pass,
                full_pass_imgsz=args.imgsz,
                skip_every=args.tile_skip_every,
                cold_start_all_tiles=not _is_mps(yolo_device),
            )
            if args.smart_tiled:
                det_source = SmartTiledYolo(
                    motion_thresh=args.motion_thresh,
                    motion_downscale=args.motion_downscale,
                    refresh_every=args.refresh_every,
                    pad_track_prior=args.track_prior_pad,
                    **tiled_kwargs,
                )
                print(f"[smart-tiled] enabled: tile={args.tile_size}px "
                      f"overlap={args.tile_overlap} "
                      f"motion_thresh={args.motion_thresh} "
                      f"refresh_every={args.refresh_every} "
                      f"pad={args.track_prior_pad}")
                mode = "yolo+smart-tiled"
            else:
                det_source = TiledYolo(**tiled_kwargs)
                print(f"[tiled] enabled: tile={args.tile_size}px overlap={args.tile_overlap}"
                      f"  full_pass={not args.tile_no_full_pass}"
                      f"  skip_every={args.tile_skip_every}")
                mode = "yolo+tiled"
        else:
            det_source = inner_yolo
            mode = "yolo+ensemble" if args.ensemble else "yolo"
        # ROI feedback always uses the underlying single-shot YOLO, not the
        # tiled or ensemble wrapper (crops are already small).
        roi_yolo_source = yolo_source
    elif args.detections_dir:
        det_source = FileSource(args.detections_dir)
        roi_yolo_source = None
        mode = "file"
    else:
        raise SystemExit("provide either --weights (live YOLO) or --detections-dir")
    print(f"[mode] {mode}")

    show_motion_gate = args.show_motion or (
        args.show and (args.smart_tiled or args.event_discovery)
    )
    if show_motion_gate and not (args.smart_tiled or args.event_discovery):
        print("[warn] viz window needs --smart-tiled or --event-discovery; disabling")
        show_motion_gate = False
    elif show_motion_gate:
        if args.event_discovery:
            print("[viz] log-event window: Smart-tile motion gate "
                  "(cyan = discovery crops; Esc closes both)")
        else:
            print("[viz] tile-choice window: Smart-tile motion gate "
                  "(boxes = 640 tiles chosen for YOLO; Esc closes both)")

    # ---- tracker ----
    cfg = BoTSORTArgs(
        track_high_thresh=args.track_high_thresh,
        track_low_thresh=args.track_low_thresh,
        new_track_thresh=args.new_track_thresh,
        match_thresh=args.match_thresh,
        track_buffer=args.track_buffer,
        cmc_method=args.cmc,
        with_reid=False,
        imm_ct_omega=args.imm_omega,
        lost_box_inflation_per_frame=args.lost_inflation,
        lost_match_thresh=args.lost_match_thresh,
    )

    # ROI feedback (only meaningful when there is a live YOLO callable)
    roi_module = None
    if args.roi_feedback:
        if roi_yolo_source is None:
            print("[warn] --roi-feedback requires --weights (live YOLO) "
                  "and is being ignored in pre-computed mode.")
        else:
            from trackers.basetrack import TrackState
            select = (TrackState.Lost, TrackState.LongLost)
            if args.roi_include_tracked:
                select = (TrackState.Tracked, TrackState.Lost, TrackState.LongLost)
            roi_module = ROIFeedback(
                yolo=roi_yolo_source,
                rescue_conf=args.roi_conf,
                rescue_imgsz=args.roi_imgsz,
                max_rois=args.roi_max,
                min_size=args.roi_min_size,
                max_size=args.roi_max_size,
                select_states=select,
            )
            print(f"[ROI] enabled: max_rois={args.roi_max}, conf={args.roi_conf}, "
                  f"imgsz={args.roi_imgsz}, select={select}")

    visual_desc = None
    if args.visual_reid:
        visual_desc = VisualDescriptor(min_pixels=args.desc_min_pixels)
        print(f"[visual-reid] enabled: dim={VisualDescriptor.DIM}, "
              f"lambda={args.desc_lambda}, max_cost={args.desc_max_cost}, "
              f"min_pixels={args.desc_min_pixels}")

    tracker = BoTSORT(cfg, frame_rate=int(round(fps)),
                      roi_feedback=roi_module,
                      visual_descriptor=visual_desc,
                      desc_lambda=args.desc_lambda,
                      desc_max_cost=args.desc_max_cost)

    if args.stitcher:
        stitch_module = TrackletStitcher(
            imm_filter=tracker.kalman_filter,
            fps=int(round(fps)),
            memory_seconds=args.stitch_seconds,
            max_mahalanobis=args.stitch_maha,
        )
        tracker.stitcher = stitch_module
        print(f"[stitcher] enabled: memory={args.stitch_seconds}s, "
              f"max_maha={args.stitch_maha}")

    # ---- writers ----
    # macOS / radioconda opencv has known instability with mp4v: a single
    # frame the encoder dislikes (often once we start drawing track
    # overlays) poisons the codec and every subsequent write fails with
    # "cap_ffmpeg.cpp:218 write FFmpeg: Failed to write frame". We try
    # avc1 (H.264) first which is far more robust, then fall back to
    # mp4v, then to XVID/.avi as a last resort.
    writer = None
    if args.no_record:
        print("[video-out] --no-record: skipping mp4 output")
    else:
        raw_writer, args.out = _open_robust_video_writer(
            args.out, fps, (width, height),
        )
        if use_threaded_io:
            writer = ThreadedVideoWriter(raw_writer, queue_size=args.io_queue)
            tag = " (threaded)" if use_threaded_io else ""
            print(f"[video-out] writing to {args.out}{tag} q={args.io_queue}")
        else:
            writer = raw_writer
            print(f"[video-out] writing to {args.out}")
    track_lines: list[str] = []

    # ---- frame source ----
    if use_threaded_io:
        reader = ThreadedVideoReader(
            source, queue_size=args.io_queue,
            max_frames=args.max_frames,
            live=live_mode,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            camera_fps=args.camera_fps,
        )
        # Camera may have negotiated a different size than we asked for.
        if reader.width and reader.height:
            width, height = reader.width, reader.height
        frame_iter = iter(reader)
        tag = "LIVE" if live_mode else "threaded"
        print(f"[video-in] {tag} reader (q={args.io_queue})")
    else:
        cap = cv2.VideoCapture(source)
        if args.camera_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
        if args.camera_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
        if args.camera_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
        reader = None
        frame_iter = None  # we'll use cap.read() in the loop

    # ---- main loop ----
    frame_id = 0
    fps_inst = fps_avg = 0.0
    t0 = time.time()
    while True:
        if frame_iter is not None:
            try:
                frame = next(frame_iter)
            except StopIteration:
                break
        else:
            ok, frame = cap.read()
            if not ok:
                break
        frame_id += 1
        if args.max_frames and frame_id > args.max_frames:
            break

        ts0 = time.time()
        dets = det_source(frame)                       # (N, 6) [x1,y1,x2,y2,score,cls]
        tracks = tracker.update(dets, frame)
        ts1 = time.time()

        # Feed track centers into next frame's smart-tile / event-discovery gating.
        if isinstance(det_source, (SmartTiledYolo, EventDiscoveryDetector)):
            centers = []
            for tk in tracks:
                x1t, y1t, x2t, y2t = tk.tlbr
                centers.append((0.5 * (x1t + x2t), 0.5 * (y1t + y2t)))
            det_source.set_track_priors(centers)
        dt = max(ts1 - ts0, 1e-6)
        fps_inst = 1.0 / dt
        fps_avg = frame_id / max(time.time() - t0, 1e-6)

        for t in tracks:
            x1, y1, x2, y2 = t.tlbr
            w, h = x2 - x1, y2 - y1
            p = t.mode_probs
            track_lines.append(
                f"{frame_id},{t.track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},"
                f"{t.score:.4f},-1,{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}"
            )
            if not args.benchmark:
                draw_track(frame, t)

        if not args.benchmark:
            overlay_hud(frame, frame_id, len(tracks), fps_inst, fps_avg)
        if writer is not None:
            _safe_write(writer, frame, (height, width))
        if args.show:
            cv2.imshow("IMM-BoT-SORT", frame)
        if show_motion_gate and isinstance(
            det_source, (SmartTiledYolo, EventDiscoveryDetector)
        ):
            gate_vis = det_source.get_gate_visualization()
            if gate_vis is not None:
                cv2.imshow("Smart-tile motion gate", gate_vis)
        if args.show or show_motion_gate:
            if cv2.waitKey(1) & 0xFF == 27:    # Esc
                break

        if frame_id % 30 == 0:
            extras = ""
            if isinstance(det_source, EventDiscoveryDetector):
                extras += (f"  track_tiles={det_source.n_track_tiles}"
                           f"  evt_raw={det_source.n_event_raw}"
                           f"  evt_crop={det_source.n_event_after_dedup}"
                           f"  crop_yolo={det_source.n_rois_run}"
                           f"  yolo_calls={det_source.n_calls}")
            if isinstance(det_source, TiledYolo):
                extras += (f"  yolo_calls={det_source.n_calls}"
                           f"  tile_dets={det_source.n_final_dets}")
                if isinstance(det_source, SmartTiledYolo):
                    # Don't call this `total` — it shadows video frame count below.
                    n_tile_gate = det_source.n_tiles_run + det_source.n_tiles_skipped
                    skip_pct = ((100.0 * det_source.n_tiles_skipped / n_tile_gate)
                                if n_tile_gate else 0.0)
                    extras += (f"  tiles_run={det_source.n_tiles_run}"
                               f"  tiles_skipped={det_source.n_tiles_skipped}"
                               f"  ({skip_pct:.0f}% skipped)")
            if isinstance(det_source, EnsembleDetector):
                extras += f"  ensemble_calls={det_source.n_calls}"
            elif args.ensemble:
                # Ensemble is wrapped inside SmartTiled / Tiled
                inner = getattr(det_source, "yolo", None)
                if isinstance(inner, EnsembleDetector):
                    extras += f"  ensemble_calls={inner.n_calls}"
            if tracker.roi_feedback is not None:
                extras += (f"  roi_runs={tracker.roi_feedback.n_rois_run}"
                           f"  roi_dets={tracker.roi_feedback.n_extra_dets}")
            if tracker.stitcher is not None:
                extras += (f"  stitches={tracker.stitcher.n_stitches}"
                           f"  mem={tracker.stitcher.memory_size}")
            if tracker.visual_descriptor is not None:
                extras += f"  descs={tracker.n_desc_extracted}"
            if reader is not None and reader.live:
                extras += f"  dropped={reader.n_dropped}"
            print(f"[run] frame {frame_id}/{total or '?'}  "
                  f"tracks={len(tracks)}  fps_avg={fps_avg:.1f}{extras}")

    if reader is not None:
        reader.close()
    else:
        cap.release()
    if writer is not None:
        if isinstance(writer, ThreadedVideoWriter):
            writer.close()
        else:
            writer.release()
    if args.show or show_motion_gate:
        cv2.destroyAllWindows()

    with open(args.out_tracks, "w") as f:
        f.write("frame,id,x1,y1,w,h,score,cls,p_cv,p_ctp,p_ctn\n")
        f.write("\n".join(track_lines))
        f.write("\n")

    print()
    if writer is not None:
        print(f"[done] wrote {args.out}")
    print(f"[done] wrote {args.out_tracks}  ({len(track_lines)} track rows)")
    end_tag = " (live)" if live_mode else ""
    print(f"[done] {frame_id} frames @ {fps_avg:.1f} fps end-to-end{end_tag}")
    if reader is not None and reader.live and reader.n_dropped:
        print(f"[done] dropped {reader.n_dropped} live frames (YOLO < source fps)")


if __name__ == "__main__":
    main()
