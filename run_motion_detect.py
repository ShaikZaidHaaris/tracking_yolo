#!/usr/bin/env python3
"""Camera-compensated motion detection on video.

Uses ego-motion warp + strict thresholds + temporal vote fusion so only
*sustained*, *noticeable* motion becomes boxes (not ocean sparkle).

Example (recommended defaults — fewer boxes):
    python3 run_motion_detect.py --video drone_footage_3.mp4 \\
        --out-vis motion_clean.mp4 --threshold-mode hybrid

Looser (more recall, noisier):
    python3 run_motion_detect.py --video ... --preset sensitive

Optional YOLO (--weights) masks targets during ego estimation only.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from trackers.compensated_motion import CameraCompensatedMotionDetector, CompensatedMotionConfig


def main() -> None:
    ap = argparse.ArgumentParser(description="Geo-compensated motion (noticeable movers)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-vis", default="motion_compensated.mp4")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--max-frames", type=int, default=None)

    ap.add_argument(
        "--preset",
        choices=("default", "sensitive", "maximum_sparsity"),
        default="default",
        help="default=balanced strict; sensitive=more boxes; maximum_sparsity=fewest boxes",
    )

    ap.add_argument("--threshold-mode", choices=("hybrid", "percentile", "mad"),
                    default=None,
                    help="override preset; hybrid = percentile+MAD+floor (recommended)")
    ap.add_argument("--percentile", type=float, default=None,
                    help="higher = fewer pixels pass (typical 96–99)")
    ap.add_argument("--min-abs-threshold", type=float, default=None,
                    help="hybrid only: min residual grey level [0..255]")
    ap.add_argument("--mad-scale", type=float, default=None)

    ap.add_argument("--gradient-weight", type=float, default=None,
                    help="0=intensity only (often calmer on water); 0.2–0.35 typical")

    ap.add_argument("--temporal-frames", type=int, default=None,
                    help="K-frame vote window (default 5)")
    ap.add_argument("--temporal-votes", type=int, default=None,
                    help="need M of K frames with motion at a pixel (default 3)")
    ap.add_argument("--no-temporal-prime", action="store_true",
                    help="show boxes before K frames exist (noisier startup)")

    ap.add_argument("--min-area", type=float, default=None)
    ap.add_argument("--min-side", type=int, default=None)
    ap.add_argument("--max-aspect", type=float, default=None)
    ap.add_argument("--min-solidity", type=float, default=None)
    ap.add_argument("--min-extent", type=float, default=None)
    ap.add_argument("--min-mean-fused", type=float, default=None,
                    help="reject weak blobs: min mean residual inside contour (0=off)")

    ap.add_argument("--median-ksize", type=int, default=None,
                    help="odd, spatial median on residual before threshold (default 5)")
    ap.add_argument("--border-frac", type=float, default=None)
    ap.add_argument("--morph-open", type=int, default=None)
    ap.add_argument("--morph-close", type=int, default=None)
    ap.add_argument("--max-boxes", type=int, default=None)

    ap.add_argument(
        "--ego-geometry",
        choices=("homography", "affine"),
        default=None,
        help="homography = planar warp (fixes bad camera cancel on sky/sea); affine = faster",
    )
    ap.add_argument("--no-photometric", action="store_true",
                    help="disable gain/offset match after warp (usually worse)")

    ap.add_argument(
        "--vis-mode",
        choices=("boxes", "border", "subtle", "heatmap"),
        default="boxes",
        help="boxes=yellow rects only (no green flood); border=contour outlines; "
             "subtle=weak green mask; heatmap=residual colormap",
    )

    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--classes", default="0")
    args = ap.parse_args()

    # Preset base configs
    bases = {
        "default": CompensatedMotionConfig(),
        "sensitive": CompensatedMotionConfig(
            threshold_mode="hybrid",
            diff_percentile=95.5,
            min_abs_threshold=10.0,
            mad_scale=5.0,
            gradient_weight=0.35,
            temporal_frames=3,
            temporal_votes_needed=2,
            min_contour_area=400.0,
            morph_open=4,
            morph_close=7,
            residual_median_ksize=3,
            min_mean_fused_in_contour=0.0,
        ),
        "maximum_sparsity": CompensatedMotionConfig(
            threshold_mode="hybrid",
            diff_percentile=98.5,
            min_abs_threshold=18.0,
            mad_scale=7.0,
            gradient_weight=0.15,
            temporal_frames=7,
            temporal_votes_needed=5,
            min_contour_area=1800.0,
            min_bbox_side_px=22,
            min_mean_fused_in_contour=22.0,
            morph_open=7,
            morph_close=11,
            residual_median_ksize=7,
        ),
    }
    cfg = bases[args.preset]

    def ov(attr: str, val):
        if val is not None:
            setattr(cfg, attr, val)

    ov("threshold_mode", args.threshold_mode)
    ov("diff_percentile", args.percentile)
    ov("min_abs_threshold", args.min_abs_threshold)
    ov("mad_scale", args.mad_scale)
    ov("gradient_weight", args.gradient_weight)
    ov("temporal_frames", args.temporal_frames)
    ov("temporal_votes_needed", args.temporal_votes)
    ov("min_contour_area", args.min_area)
    ov("min_bbox_side_px", args.min_side)
    ov("max_aspect_ratio", args.max_aspect)
    ov("min_solidity", args.min_solidity)
    ov("min_extent", args.min_extent)
    ov("min_mean_fused_in_contour", args.min_mean_fused)
    ov("residual_median_ksize", args.median_ksize)
    ov("ignore_border_frac", args.border_frac)
    ov("morph_open", args.morph_open)
    ov("morph_close", args.morph_close)
    ov("max_boxes", args.max_boxes)
    ov("ego_geometry", args.ego_geometry)
    if args.no_photometric:
        cfg.photometric_match = False

    cfg.temporal_primed_only = not args.no_temporal_prime

    # Recreate detector so deque maxlen matches cfg.temporal_frames
    det = CameraCompensatedMotionDetector(cfg=cfg)

    yolo = None
    if args.weights:
        from run_video import YoloSource

        cls_list = [int(x) for x in args.classes.split(",") if x.strip()]
        yolo = YoloSource(
            args.weights, conf=args.conf, iou=0.45, imgsz=args.imgsz,
            device=args.device, classes=cls_list,
        )

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out_vis, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise SystemExit(f"could not open writer {args.out_vis}")

    rows = []
    frame_id = 0
    t0 = time.time()
    print(f"[motion] {args.video}  {W}x{H} @ {fps:.2f} fps  frames={total or '?'}")
    print(f"[motion] preset={args.preset}  mode={cfg.threshold_mode}  "
          f"pctl={cfg.diff_percentile}  min_abs={cfg.min_abs_threshold}  "
          f"temporal={cfg.temporal_votes_needed}/{cfg.temporal_frames}  "
          f"min_area={cfg.min_contour_area}")
    print(f"[motion] ego_geometry={cfg.ego_geometry}  photometric={cfg.photometric_match}  "
          f"vis={args.vis_mode}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        if args.max_frames and frame_id > args.max_frames:
            break

        dets_xyxy = None
        if yolo is not None:
            d = yolo(frame)
            if len(d):
                dets_xyxy = d[:, :4]

        out = det.process(frame, detections_tlbr=dets_xyxy)

        vis = frame.copy()
        if args.vis_mode == "subtle":
            ov_mask = np.zeros_like(frame)
            ov_mask[:, :, 1] = (out["mask"].astype(np.float32) * 0.42).astype(np.uint8)
            vis = cv2.addWeighted(vis, 0.92, ov_mask, 0.14, 0)
        elif args.vis_mode == "heatmap":
            d = out["diff"]
            p99 = float(np.percentile(d, 99)) + 1e-6
            n = np.clip(d / p99, 0, 1)
            hm = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            vis = cv2.addWeighted(frame, 0.55, hm, 0.45, 0)
        elif args.vis_mode == "border":
            cv2.drawContours(vis, out["contours"], -1, (80, 255, 160), 2)
        # boxes: no green overlay (avoids “everything is green”)

        for b in out["boxes_xyxy"]:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        st = out["ego_stats"]
        hud = (
            f"f={frame_id} boxes={len(out['boxes_xyxy'])} "
            f"ego θ={st.theta_deg:+.2f}° "
            f"inl={st.inlier_ratio:.2f}"
        )
        cv2.putText(vis, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (80, 255, 255), 2, cv2.LINE_AA)

        writer.write(vis)

        for bi, b in enumerate(out["boxes_xyxy"]):
            rows.append({
                "frame": frame_id,
                "box_id": bi,
                "x1": round(float(b[0]), 2),
                "y1": round(float(b[1]), 2),
                "x2": round(float(b[2]), 2),
                "y2": round(float(b[3]), 2),
            })

        if frame_id % 60 == 0:
            dt = max(time.time() - t0, 1e-6)
            print(f"[motion] frame {frame_id}  {frame_id/dt:.1f} fps")

    cap.release()
    writer.release()

    if args.out_csv and rows:
        keys = list(rows[0].keys())
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"[motion] wrote {args.out_csv} ({len(rows)} rows)")
    print(f"[motion] wrote {args.out_vis}")
    print(f"[motion] done {frame_id} frames @ "
          f"{frame_id/max(time.time()-t0,1e-6):.1f} fps")


if __name__ == "__main__":
    main()
