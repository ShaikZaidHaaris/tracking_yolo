#!/usr/bin/env python3
"""Side-by-side two MP4s with optional frame skip for sync.

For vid_6, real events start ~11.13 s into the RGB timeline — skip the
first 334 RGB frames (see V2CE output/vid_6_rgb_pseudo_detections.txt).

Example:
    python stitch_side_by_side.py \\
        --left  out_vid_6_tracked_2.mp4 \\
        --right ../V2CE-Toolbox-master/output/vid_6_real_events_yolo.mp4 \\
        --left-skip 334 \\
        --left-label "RGB tracked" \\
        --right-label "Real events YOLO" \\
        -o out_vid_6_rgb_vs_events.mp4
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def parse_sync_from_detections(path: str) -> int | None:
    """Read `# sync_start_frame: N` from a V2CE detection export header."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("# sync_start_frame:"):
                    m = re.search(r"sync_start_frame:\s*(\d+)", line)
                    if m:
                        return int(m.group(1))
    except OSError:
        pass
    return None


def _label(img: np.ndarray, text: str, x: int = 10) -> None:
    cv2.putText(img, text, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 1, cv2.LINE_AA)


def _fit_panel(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    if frame.shape[1] == w and frame.shape[0] == h:
        return frame
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)


def open_writer(out_path: str, fps: float, size_wh: tuple[int, int]
                ) -> tuple[cv2.VideoWriter, str]:
    p = Path(out_path)
    for codec in ("avc1", "mp4v", "XVID"):
        target = str(p.with_suffix(".mp4" if codec != "XVID" else ".avi"))
        w = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*codec), float(fps), size_wh)
        if w.isOpened():
            print(f"[out] codec={codec}  path={target}")
            return w, target
    raise RuntimeError(f"could not open video writer for {out_path}")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    v2ce = root.parent / "V2CE-Toolbox-master"
    ap = argparse.ArgumentParser(description="Side-by-side two synced videos")
    ap.add_argument("--left", required=True, help="left panel video (RGB)")
    ap.add_argument("--right", required=True, help="right panel video (events)")
    ap.add_argument("-o", "--out", default="out_side_by_side.mp4")
    ap.add_argument("--left-skip", type=int, default=0,
                    help="frames to skip at start of left video (RGB lead-in)")
    ap.add_argument("--right-skip", type=int, default=0,
                    help="frames to skip at start of right video")
    ap.add_argument(
        "--sync-from-detections",
        default=str(v2ce / "output" / "vid_6_rgb_pseudo_detections.txt"),
        help="if --left-skip is 0, read sync_start_frame from this file when present",
    )
    ap.add_argument("--left-label", default="RGB")
    ap.add_argument("--right-label", default="Events")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="cap output length (0 = min of both streams after skip)")
    ap.add_argument("--show", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    left_skip = args.left_skip
    if left_skip == 0 and args.sync_from_detections:
        auto = parse_sync_from_detections(args.sync_from_detections)
        if auto:
            left_skip = auto
            print(f"[sync] left-skip={left_skip} from {args.sync_from_detections}")

    cap_l = cv2.VideoCapture(args.left)
    cap_r = cv2.VideoCapture(args.right)
    if not cap_l.isOpened():
        raise FileNotFoundError(f"could not open left video: {args.left}")
    if not cap_r.isOpened():
        raise FileNotFoundError(f"could not open right video: {args.right}")

    wl = int(cap_l.get(cv2.CAP_PROP_FRAME_WIDTH))
    hl = int(cap_l.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = int(cap_r.get(cv2.CAP_PROP_FRAME_WIDTH))
    hr = int(cap_r.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_l = cap_l.get(cv2.CAP_PROP_FPS) or 30.0
    fps_r = cap_r.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps_l if fps_l > 0 else fps_r
    if fps <= 0 or fps > 240:
        fps = 30.0

    nl = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    nr = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    out_h = max(hl, hr)
    out_w = max(wl, wr)
    out_size = (out_w * 2, out_h)

    if left_skip:
        cap_l.set(cv2.CAP_PROP_POS_FRAMES, left_skip)
    if args.right_skip:
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, args.right_skip)

    left_avail = max(0, nl - left_skip) if nl else 10**9
    right_avail = max(0, nr - args.right_skip) if nr else 10**9
    n_out = min(left_avail, right_avail)
    if args.max_frames > 0:
        n_out = min(n_out, args.max_frames)

    print(f"[left]  {args.left}  {wl}x{hl} @ {fps_l:.2f} fps  skip={left_skip}  avail≈{left_avail}")
    print(f"[right] {args.right}  {wr}x{hr} @ {fps_r:.2f} fps  skip={args.right_skip}  avail≈{right_avail}")
    print(f"[out]   {out_size[0]}x{out_size[1]} @ {fps:.2f} fps  frames={n_out}")

    writer, out_path = open_writer(args.out, fps, out_size)
    t0 = time.perf_counter()

    for i in range(n_out):
        ok_l, fl = cap_l.read()
        ok_r, fr = cap_r.read()
        if not ok_l or not ok_r:
            print(f"[warn] stream ended early at output frame {i}")
            break

        fl = _fit_panel(fl, out_w, out_h)
        fr = _fit_panel(fr, out_w, out_h)
        _label(fl, args.left_label)
        _label(fr, args.right_label, x=10)
        cv2.line(fr, (0, 0), (0, out_h - 1), (64, 64, 64), 1)

        panel = np.ascontiguousarray(np.hstack([fl, fr]))
        writer.write(panel)

        if args.show:
            cv2.imshow("side-by-side", panel)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        if (i + 1) % 300 == 0 or i + 1 == n_out:
            elapsed = time.perf_counter() - t0
            print(f"[run] {i + 1}/{n_out}  {((i + 1) / max(elapsed, 1e-6)):.1f} fps")

    cap_l.release()
    cap_r.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    print(f"[done] wrote {out_path}  ({n_out} frames in {elapsed:.1f}s)")


if __name__ == "__main__":
    main()
