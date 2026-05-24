"""End-to-end smoke test on a synthetic maneuvering target.

No YOLO required - we generate per-frame "detections" along a trajectory
that is C1-continuous: a straight cruise, a smooth half-circle (the velocity
direction matches the cruise tangent at entry/exit), then another straight
cruise. The target's *speed* is constant; only its direction changes.

Feeding these detections to the IMM-BoT-SORT tracker should:
    * keep a single track ID across all 3 phases,
    * show p_CV dominate during the cruises,
    * show one of p_CT+/p_CT- rise during the turn,
    * show p_CV recover after the turn.

Run:
    python run_demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trackers.imm_bot_sort import BoTSORT, BoTSORTArgs


# -- Trajectory parameters -------------------------------------------------
SPEED = 6.0          # pixels / frame (constant)
TURN_OMEGA = 0.10    # rad / frame  (matches kf.ct_omega in the tracker)
RADIUS = SPEED / TURN_OMEGA   # so |v| = R * omega is preserved through the arc

PHASE1_FRAMES = 30
PHASE2_FRAMES = int(np.pi / TURN_OMEGA)   # half-circle ~ 31 frames
PHASE3_FRAMES = 30
N_FRAMES = PHASE1_FRAMES + PHASE2_FRAMES + PHASE3_FRAMES


def make_trajectory(seed: int = 0) -> np.ndarray:
    """Constant-speed C1 path: straight, half-circle, straight. Returns (N,4) tlbr."""
    rng = np.random.default_rng(seed)
    bw, bh = 40.0, 40.0    # drone-sized box

    cx, cy = 200.0, 300.0
    heading = 0.0          # radians, +x

    # Center-of-circle for phase 2 will be set at phase boundary.
    circ_cx = circ_cy = 0.0
    entry_angle = 0.0

    out = []
    phase = 1
    s_in_phase = 0
    for k in range(N_FRAMES):
        if phase == 1:
            cx += SPEED * np.cos(heading)
            cy += SPEED * np.sin(heading)
            s_in_phase += 1
            if s_in_phase >= PHASE1_FRAMES:
                # Set up circular arc (left turn): center is 90 deg to the
                # left of the heading at distance RADIUS.
                circ_cx = cx + RADIUS * np.cos(heading + np.pi / 2)
                circ_cy = cy + RADIUS * np.sin(heading + np.pi / 2)
                entry_angle = np.arctan2(cy - circ_cy, cx - circ_cx)
                phase = 2
                s_in_phase = 0

        elif phase == 2:
            ang = entry_angle + TURN_OMEGA * s_in_phase
            cx = circ_cx + RADIUS * np.cos(ang)
            cy = circ_cy + RADIUS * np.sin(ang)
            s_in_phase += 1
            if s_in_phase >= PHASE2_FRAMES:
                # Heading is tangent to the arc at the exit point.
                heading = ang + np.pi / 2
                phase = 3
                s_in_phase = 0

        else:
            cx += SPEED * np.cos(heading)
            cy += SPEED * np.sin(heading)

        # Detector noise on the bbox center
        n = rng.normal(scale=0.5, size=2)
        x1, y1 = cx + n[0] - bw / 2, cy + n[1] - bh / 2
        x2, y2 = x1 + bw, y1 + bh
        out.append([x1, y1, x2, y2])

    return np.asarray(out, dtype=float)


def main() -> None:
    traj = make_trajectory()

    cfg = BoTSORTArgs(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        match_thresh=0.85,    # cost threshold (1 - IoU)
        cmc_method="none",    # no CMC (no real frame)
        with_reid=False,
        imm_ct_omega=TURN_OMEGA,
    )
    tracker = BoTSORT(cfg, frame_rate=30)

    print(f"{'frame':>5}  {'id':>3}  {'cx':>7} {'cy':>7}  {'p_CV':>5} {'p_CT+':>5} {'p_CT-':>5}  phase")
    boundaries = (PHASE1_FRAMES - 1, PHASE1_FRAMES,
                  PHASE1_FRAMES + PHASE2_FRAMES - 1,
                  PHASE1_FRAMES + PHASE2_FRAMES)

    for k, tlbr in enumerate(traj):
        det = np.array([[*tlbr, 0.95]], dtype=float)
        tracks = tracker.update(det, img=None)
        if k % 5 == 0 or k in boundaries:
            if k < PHASE1_FRAMES:
                phase = "cruise-1"
            elif k < PHASE1_FRAMES + PHASE2_FRAMES:
                phase = "turn   "
            else:
                phase = "cruise-2"
            for t in tracks:
                cx, cy = t.xywh[0], t.xywh[1]
                p = t.mode_probs
                print(f"{k:5d}  {t.track_id:3d}  {cx:7.1f} {cy:7.1f}"
                      f"  {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}  {phase}")

    print()
    n_unique_ids = len({t.track_id for t in tracker.tracked_stracks}
                       | {t.track_id for t in tracker.lost_stracks}
                       | {t.track_id for t in tracker.removed_stracks})
    print(f"unique track IDs over the run: {n_unique_ids}")
    print(f"frames                       : {N_FRAMES}")
    print(f"final tracked count          : {len(tracker.tracked_stracks)}")
    print(f"lost tracks                  : {len(tracker.lost_stracks)}")
    print(f"removed tracks               : {len(tracker.removed_stracks)}")


if __name__ == "__main__":
    main()
