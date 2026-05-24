"""Preview the DVS-style event-motion detector on a video.

No YOLO, no tracker — just the same ``DvsEventMotionDetector`` that
``run_video.py --dvs-motion`` builds, rendered live so you can verify the
event camera + persistent-blob tracker is doing the right thing before
plugging into the full pipeline.

Output (per frame):

  ┌──────────────────────┬──────────────────────┐
  │     RGB (left)       │   Events (right)     │   <- with --side-by-side
  └──────────────────────┴──────────────────────┘

or events-only (default), which matches the look of
``live_esim_webcam.py --events-only``.

Cyan boxes = confirmed "moving clumps" (persistent blob tracker output) —
these are the exact ROIs that would be fed to YOLO under
``--event-discovery --dvs-motion``.

Top-left tag:
  trk=N    # active confirmed tracks
  hot=X%   # % of frame masked as hot pixels (static flicker)
  inl=N    # homography ego-comp inliers (low = ego skipped)
  conf=N   # confirmed event ActivityBoxes emitted this frame

Usage:
  python preview_dvs_motion.py --video vid_6.mp4 --show
  python preview_dvs_motion.py --video vid_6.mp4 --out preview.mp4
  python preview_dvs_motion.py --video vid_6.mp4 --side-by-side --show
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

from trackers.dvs_event_motion import DvsEventMotionDetector
from trackers.log_event_motion import ActivityBox


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", required=True, help="input video path")
    ap.add_argument("--out", default="",
                    help="optional MP4 to save the event panel "
                         "(side-by-side if --side-by-side, else events-only)")
    ap.add_argument("--clean-out", default="",
                    help="save a CLEAN DVS-rendered MP4 (no boxes, no HUD) "
                         "that can be fed straight into run_video.py as the "
                         "video input for an event-trained YOLO model")
    ap.add_argument("--clean-encoding", default="hot",
                    choices=("hot", "polarity", "gray"),
                    help="how to render --clean-out frames: 'hot' = COLORMAP_HOT "
                         "of |Δlog|; 'polarity' = red/blue ON/OFF events; "
                         "'gray' = single-channel |Δlog| replicated to BGR")
    ap.add_argument("--side-by-side", action="store_true",
                    help="render RGB left + events right (default: events only)")
    ap.add_argument("--show", action="store_true",
                    help="open a live cv2.imshow window (Esc to quit)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="stop after N frames (0 = whole video)")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="seek to this frame index before starting")
    ap.add_argument("--min-show-score", type=float, default=3.0,
                    help="only draw boxes with score ≥ this (default 3)")

    # DVS knobs — defaults match run_video.py --dvs-motion (clean-preset)
    ap.add_argument("--thresh", type=float, default=0.18,
                    help="DVS contrast threshold θ on log brightness")
    ap.add_argument("--downscale", type=int, default=2,
                    help="run DVS pipeline at 1/N resolution")
    ap.add_argument("--blur-sigma", type=float, default=0.8,
                    help="Gaussian σ on gray before log (kills grain)")
    ap.add_argument("--baseline-leak", type=float, default=0.08,
                    help="leaky baseline α: baseline += α*(cur-baseline)")
    ap.add_argument("--no-ego", action="store_true",
                    help="disable homography ego-motion compensation")
    ap.add_argument("--no-hot-pixel", action="store_true",
                    help="disable hot-pixel mask")
    ap.add_argument("--hot-pixel-rate", type=float, default=0.25)
    ap.add_argument("--hot-pixel-alpha", type=float, default=0.015)
    ap.add_argument("--refractory-ms", type=float, default=2.0)
    ap.add_argument("--ba-window-ms", type=float, default=10.0)
    ap.add_argument("--track-min-age", type=int, default=3)
    ap.add_argument("--track-min-disp", type=float, default=4.0)
    ap.add_argument("--track-assoc-px", type=float, default=40.0)
    ap.add_argument("--track-min-area", type=int, default=3)
    ap.add_argument("--track-max-area-frac", type=float, default=0.04,
                    help="reject confirmed blobs covering more than this "
                         "fraction of the (downscaled) frame. Drones are "
                         "tiny; large blobs are parallax / wall residuals.")
    ap.add_argument("--area-penalty-px2", type=float, default=600.0,
                    help="blob area (detector px) at which the area factor "
                         "drops to e^-1 in the score. Higher = more lenient "
                         "with bigger blobs; 0 disables the penalty.")
    # Direction coherence
    ap.add_argument("--disp-decay", type=float, default=0.85,
                    help="decay β for the displacement vector / path length "
                         "(~7-frame window at 0.85)")
    ap.add_argument("--coherence-weight", type=float, default=4.0,
                    help="boost for smooth-motion tracks (drone). Flickers "
                         "have coherence ≈ 0 and aren't affected.")
    ap.add_argument("--coherence-exp", type=float, default=2.0,
                    help="nonlinearity on coherence; >1 means only nearly-"
                         "perfect straight motion gets the full boost")
    ap.add_argument("--predictive-min-coherence", type=float, default=0.5,
                    help="min coherence to emit predictive crops")
    ap.add_argument("--velocity-coherence-gate", type=float, default=2.0,
                    help="velocity boost *= coherence^gate (flicker can't "
                         "win on raw speed alone)")
    ap.add_argument("--jitter-penalty-weight", type=float, default=4.0,
                    help="penalise EMA speed ≫ coherent speed (0=off)")
    ap.add_argument("--score-attack-alpha", type=float, default=0.55,
                    help="how fast ranking metrics rise on acceleration")
    ap.add_argument("--score-release-decay", type=float, default=0.93,
                    help="per-frame hold when decelerating from a peak "
                         "(0.93 ≈ 70%% left after 10 slow frames)")
    ap.add_argument("--score-slow-drop-min-speed", type=float, default=1.5,
                    help="only slow-drop speed when peak was above this")
    ap.add_argument("--score-slow-drop-min-coherence", type=float, default=0.35,
                    help="only slow-drop coherence when peak was above this")
    # velocity weighting + predictive crops
    ap.add_argument("--velocity-weight", type=float, default=2.5,
                    help="how strongly speed boosts an event's score "
                         "(0=ignore, 2.5=fast drone ≈3.5x more weight)")
    ap.add_argument("--velocity-scale-px", type=float, default=4.0,
                    help="px/frame (full-res) where velocity weighting saturates")
    ap.add_argument("--predictive-min-speed", type=float, default=1.5,
                    help="min px/frame to emit lookahead crops")
    ap.add_argument("--predictive-lookahead", type=float, default=3.0,
                    help="frames ahead to predict the drone's position")
    ap.add_argument("--max-predictive-crops", type=int, default=2,
                    help="max extra predictive crops per moving track")
    ap.add_argument("--fast-crop-scale", type=float, default=1.4,
                    help="enlarge crop by up to this factor for fast movers")

    # crop shape
    ap.add_argument("--pad-px", type=int, default=24)
    ap.add_argument("--min-crop", type=int, default=320)
    ap.add_argument("--max-crop", type=int, default=640)
    return ap.parse_args()


def render_events_panel(
    frame: np.ndarray,
    motion: DvsEventMotionDetector,
    boxes: list[ActivityBox],
    frame_id: int,
    fps_inst: float,
    fps_avg: float,
    *,
    n_boxes_raw: int = 0,
    min_show_score: float = 3.0,
) -> np.ndarray:
    """Dim frame + |Δlog| heatmap + cyan confirmed-event boxes + HUD."""
    H, W = frame.shape[:2]
    vis = (frame.astype(np.float32) * 0.25).astype(np.uint8)

    delta = motion._last_delta
    if delta is not None:
        heat = np.abs(delta)
        heat = (255.0 * np.clip(heat / max(motion.thresh * 3.0, 1e-6), 0, 1)).astype(np.uint8)
        heat = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
        heat_c = cv2.applyColorMap(heat, cv2.COLORMAP_HOT)
        vis = cv2.addWeighted(vis, 0.5, heat_c, 0.5, 0)

    # Colour by source so the legend survives NMS reordering:
    #   cyan    = base crop on a confirmed moving track
    #   magenta = predictive lookahead crop along the velocity vector
    n_base_surviving = 0
    n_pred_surviving = 0
    for b in boxes:
        is_pred = b.source == "event_pred"
        if is_pred:
            n_pred_surviving += 1
        else:
            n_base_surviving += 1
        color = (255, 80, 220) if is_pred else (0, 255, 255)
        thickness = 2 if is_pred else 3
        cv2.rectangle(vis, (b.x1, b.y1), (b.x2 - 1, b.y2 - 1), color, thickness)
        tag = f"pred s={b.score:.2f}" if is_pred else f"evt s={b.score:.2f}"
        cv2.putText(
            vis, tag, (b.x1 + 4, b.y1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )

    hud_lines = [
        f"DVS event preview   frame {frame_id}   "
        f"inst {fps_inst:5.1f} fps   avg {fps_avg:5.1f} fps",
        f"trk={motion.last_active_confirmed}   "
        f"hot={motion.last_hot_pct:4.1f}%   "
        f"inl={motion.last_ego_inliers}   "
        f"boxes={len(boxes)}/{n_boxes_raw} shown (s≥{min_show_score:.0f}) "
        f"({n_base_surviving} base + {n_pred_surviving} pred)   "
        f"vmax={motion.last_max_speed_pxf:.1f}px/f   "
        f"coh_max={motion.last_max_coherence:.2f}   "
        f"jitter_max={motion.last_max_jitter:.2f}"
        f"{'   (ego skipped)' if not motion.last_ego_reliable else ''}",
    ]
    for i, txt in enumerate(hud_lines):
        y = 26 + i * 24
        cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def render_clean_dvs(
    frame_hw: tuple[int, int],
    motion: DvsEventMotionDetector,
    encoding: str = "hot",
) -> np.ndarray:
    """DVS-only frame for a downstream YOLO. No boxes, no HUD.

    The output is full-resolution (matches the input video size) so it
    drops into run_video.py without resolution changes.
    """
    H, W = frame_hw
    delta = motion._last_delta
    if delta is None:
        return np.zeros((H, W, 3), dtype=np.uint8)

    if encoding == "polarity":
        # Red = positive events (brightening), blue = negative (darkening).
        # Scale by ±3θ so saturation matches the heatmap mode.
        s = max(motion.thresh * 3.0, 1e-6)
        pos = np.clip(delta / s, 0.0, 1.0)
        neg = np.clip(-delta / s, 0.0, 1.0)
        zeros = np.zeros_like(delta)
        bgr_small = np.stack(
            [(255.0 * neg).astype(np.uint8),       # B = OFF
             zeros.astype(np.uint8),               # G unused
             (255.0 * pos).astype(np.uint8)],      # R = ON
            axis=-1,
        )
        out = cv2.resize(bgr_small, (W, H), interpolation=cv2.INTER_NEAREST)
        return out

    mag = np.abs(delta)
    mag = (255.0 * np.clip(mag / max(motion.thresh * 3.0, 1e-6), 0, 1)).astype(np.uint8)
    mag = cv2.resize(mag, (W, H), interpolation=cv2.INTER_LINEAR)
    if encoding == "gray":
        return cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
    return cv2.applyColorMap(mag, cv2.COLORMAP_HOT)


def render_side_by_side(rgb: np.ndarray, events: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    panel = np.hstack([rgb, events])
    cv2.putText(panel, "RGB", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, "RGB", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(panel, (w, 0), (w, h - 1), (64, 64, 64), 1)
    return panel


def open_writer(out_path: str, fps: float, size_wh: tuple[int, int]
                ) -> tuple[cv2.VideoWriter, str]:
    """Try a few codecs in order of robustness on macOS."""
    p = Path(out_path)
    candidates = [
        ("avc1", str(p.with_suffix(".mp4"))),
        ("mp4v", str(p.with_suffix(".mp4"))),
        ("XVID", str(p.with_suffix(".avi"))),
    ]
    for codec, target in candidates:
        w = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*codec), float(fps), size_wh)
        if w.isOpened():
            print(f"[video-out] codec={codec}  path={target}")
            return w, target
    raise RuntimeError(f"could not open any video writer for {out_path}")


def main() -> None:
    args = parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    print(f"[video] {args.video}  {width}x{height} @ {fps:.2f} fps, {total} frames")

    if args.start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    motion = DvsEventMotionDetector(
        thresh=args.thresh,
        downscale=args.downscale,
        pad_px=args.pad_px,
        min_side=max(64, args.min_crop),
        max_side=args.max_crop,
        blur_sigma=args.blur_sigma,
        baseline_leak=args.baseline_leak,
        use_ego=not args.no_ego,
        hot_pixel=not args.no_hot_pixel,
        hot_pixel_rate=args.hot_pixel_rate,
        hot_pixel_alpha=args.hot_pixel_alpha,
        refractory_ms=args.refractory_ms,
        ba_window_ms=args.ba_window_ms,
        source_fps=fps,
        track_min_age=args.track_min_age,
        track_min_disp=args.track_min_disp,
        track_assoc_px=args.track_assoc_px,
        track_min_area=args.track_min_area,
        track_max_area_frac=args.track_max_area_frac,
        track_disp_decay=args.disp_decay,
        velocity_weight=args.velocity_weight,
        velocity_scale_px=args.velocity_scale_px,
        predictive_min_speed=args.predictive_min_speed,
        predictive_lookahead_frames=args.predictive_lookahead,
        max_predictive_crops=args.max_predictive_crops,
        fast_crop_scale=args.fast_crop_scale,
        area_penalty_px2=args.area_penalty_px2,
        coherence_weight=args.coherence_weight,
        coherence_exp=args.coherence_exp,
        predictive_min_coherence=args.predictive_min_coherence,
        velocity_coherence_gate=args.velocity_coherence_gate,
        jitter_penalty_weight=args.jitter_penalty_weight,
        score_attack_alpha=args.score_attack_alpha,
        score_release_decay=args.score_release_decay,
        score_slow_drop_min_speed=args.score_slow_drop_min_speed,
        score_slow_drop_min_coherence=args.score_slow_drop_min_coherence,
    )

    print(f"[dvs] θ={args.thresh}  ds={args.downscale}  blur_σ={args.blur_sigma}  "
          f"leak={args.baseline_leak}  ego={'homog' if not args.no_ego else 'off'}")
    print(f"[dvs] hot_pixel={'on' if not args.no_hot_pixel else 'off'} "
          f"(rate={args.hot_pixel_rate}, α={args.hot_pixel_alpha})  "
          f"refractory={args.refractory_ms}ms  BA={args.ba_window_ms}ms")
    print(f"[dvs] tracker: min_age≥{args.track_min_age}  min_disp≥{args.track_min_disp}px  "
          f"assoc<{args.track_assoc_px}px  min_area≥{args.track_min_area}")

    writer = None
    out_size: tuple[int, int] | None = None
    if args.out:
        out_size = (width * 2 if args.side_by_side else width, height)
        writer, args.out = open_writer(args.out, fps, out_size)
        print(f"[video-out] writing to {args.out}")

    clean_writer = None
    if args.clean_out:
        clean_writer, args.clean_out = open_writer(args.clean_out, fps, (width, height))
        print(f"[clean-out] writing CLEAN DVS frames (encoding={args.clean_encoding}) "
              f"to {args.clean_out}")

    win_name = "DVS event preview  [Esc=quit]"
    frame_id = 0
    t0 = time.time()
    fps_inst = fps_avg = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            if args.max_frames and frame_id > args.max_frames:
                break

            ts0 = time.time()
            boxes_raw = motion.update(frame)
            boxes = [b for b in boxes_raw if b.score >= args.min_show_score]
            ts1 = time.time()
            dt = max(ts1 - ts0, 1e-6)
            fps_inst = 1.0 / dt
            fps_avg = frame_id / max(time.time() - t0, 1e-6)

            events_panel = render_events_panel(
                frame, motion, boxes, frame_id, fps_inst, fps_avg,
                n_boxes_raw=len(boxes_raw),
                min_show_score=args.min_show_score,
            )
            out_frame = (render_side_by_side(frame, events_panel)
                         if args.side_by_side else events_panel)

            if writer is not None:
                writer.write(out_frame)
            if clean_writer is not None:
                clean_writer.write(
                    render_clean_dvs((height, width), motion, args.clean_encoding)
                )

            if args.show:
                cv2.imshow(win_name, out_frame)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break

            if frame_id % 30 == 0:
                print(
                    f"[run] frame {frame_id}/{total or '?'}  "
                    f"trk={motion.last_active_confirmed}  "
                    f"hot={motion.last_hot_pct:4.1f}%  "
                    f"inl={motion.last_ego_inliers}  "
                    f"conf_boxes={len(boxes)}/{len(boxes_raw)}  "
                    f"fps_avg={fps_avg:.1f}"
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if clean_writer is not None:
            clean_writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"[done] {frame_id} frames @ {fps_avg:.1f} fps end-to-end")
    if args.out:
        print(f"[done] wrote {args.out}")
    if args.clean_out:
        print(f"[done] wrote {args.clean_out} (clean DVS video; feed to run_video.py)")


if __name__ == "__main__":
    main()
