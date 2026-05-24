#!/usr/bin/env python3
"""Offline camera ego-motion from video only.

Uses RobustAffineEgoMotion: Shi-Tomasi corners → pyramid LK → forward-backward
consistency → RANSAC partial affine (similarity + translation) → temporal EMA.

Writes CSV with per-frame motion parameters and optional annotated preview video.

Example:
    python3 run_ego_motion.py --video drone_footage_3.mp4 \\
        --out-csv ego_path.csv --out-vis ego_preview.mp4 --max-frames 1800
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

from trackers.ego_motion import RobustAffineEgoMotion, RobustEgoMotionConfig


def main() -> None:
    ap = argparse.ArgumentParser(description="Robust camera motion from monocular video")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-csv", default="ego_motion.csv")
    ap.add_argument("--out-vis", default=None,
                    help="optional MP4 with overlays (same codec caveats as run_video)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--sky-band", type=float, default=0.55,
                    help="prefer features in upper fraction of frame (0–1)")
    ap.add_argument("--smooth-alpha", type=float, default=0.35)
    args = ap.parse_args()

    cfg = RobustEgoMotionConfig(
        downscale=max(1, args.downscale),
        sky_band=float(np.clip(args.sky_band, 0.05, 1.0)),
        smooth_alpha=float(np.clip(args.smooth_alpha, 0.0, 0.99)),
    )
    ego = RobustAffineEgoMotion(cfg)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    print(f"[ego] {args.video}  {W}x{H} @ {fps:.2f} fps  frames={total or '?'}")
    print(f"[ego] robust_fb: downscale={cfg.downscale} sky_band={cfg.sky_band}")

    writer = None
    if args.out_vis:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.out_vis, fourcc, fps, (W, H))
        if not writer.isOpened():
            raise SystemExit(f"could not open writer {args.out_vis}")

    rows = []
    Tcum = np.eye(3, dtype=np.float64)
    frame_id = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        if args.max_frames and frame_id > args.max_frames:
            break

        Haff, st = ego.estimate(frame, detections_tlbr=None)

        Th = np.vstack([Haff, [0.0, 0.0, 1.0]])
        if frame_id > 1:
            Tcum = Th @ Tcum

        cum_tx = float(Tcum[0, 2])
        cum_ty = float(Tcum[1, 2])
        Racc = Tcum[:2, :2]
        cum_th = float(np.degrees(np.arctan2(Racc[1, 0], Racc[0, 0])))

        rows.append({
            "frame": frame_id,
            "tx_px": round(st.tx, 4),
            "ty_px": round(st.ty, 4),
            "theta_deg": round(st.theta_deg, 4),
            "scale": round(st.scale, 6),
            "n_fb": st.n_fb_inliers,
            "n_ransac": st.n_ransac_inliers,
            "inl_ratio": round(st.inlier_ratio, 4),
            "fallback": int(st.used_fallback_identity),
            "cum_tx": round(cum_tx, 4),
            "cum_ty": round(cum_ty, 4),
            "cum_theta_deg": round(cum_th, 4),
        })

        if writer is not None:
            vis = frame.copy()
            y0 = 28
            lines = [
                f"f={frame_id}  theta={st.theta_deg:+.2f}deg  t=({st.tx:+.1f},{st.ty:+.1f})px",
                f"inliers FB/RANSAC={st.n_fb_inliers}/{st.n_ransac_inliers}  "
                f"ratio={st.inlier_ratio:.2f}  id={int(st.used_fallback_identity)}",
                f"cum ~ ({cum_tx:+.0f},{cum_ty:+.0f})px  {cum_th:+.2f}deg",
            ]
            for i, ln in enumerate(lines):
                cv2.putText(vis, ln, (12, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 255, 255), 2, cv2.LINE_AA)
            writer.write(vis)

        if frame_id % 60 == 0:
            dt = max(time.time() - t0, 1e-6)
            print(f"[ego] frame {frame_id}  {frame_id/dt:.1f} fps proc")

    cap.release()
    if writer is not None:
        writer.release()

    if rows:
        keys = list(rows[0].keys())
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    print(f"[ego] wrote {args.out_csv}  ({len(rows)} rows)")
    if args.out_vis:
        print(f"[ego] wrote {args.out_vis}")
    print(f"[ego] done  {len(rows)} frames @ {len(rows)/max(time.time()-t0,1e-6):.1f} fps")


if __name__ == "__main__":
    main()
