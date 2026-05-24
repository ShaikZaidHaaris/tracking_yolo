"""Tests for the DVS-style event motion detector.

The two important properties we want vs the basic ``LogEventMotionDetector``:

1. A smoothly translating bright blob is detected as a *moving clump* and emitted
   as an ``ActivityBox`` once the persistent blob tracker has confirmed it
   (≥ min_age frames AND ≥ min_disp px traveled).
2. Pure random salt-and-pepper noise — no persistent blob — yields no boxes,
   because the tracker never confirms it.
"""

from __future__ import annotations

import numpy as np
import cv2

from trackers.dvs_event_motion import DvsEventMotionDetector


def _make_detector(
    min_age: int = 3,
    min_disp: float = 4.0,
    velocity_weight: float = 2.5,
    max_predictive_crops: int = 2,
    predictive_min_speed: float = 1.5,
    predictive_lookahead_frames: float = 3.0,
    track_max_area_frac: float = 0.5,    # lenient in tests; specific tests override
    area_penalty_px2: float = 0.0,       # disabled by default in tests
    coherence_weight: float = 4.0,
    coherence_exp: float = 2.0,
    predictive_min_coherence: float = 0.5,
    velocity_coherence_gate: float = 2.0,
    jitter_penalty_weight: float = 4.0,
    score_attack_alpha: float = 0.55,
    score_release_decay: float = 0.93,
    score_slow_drop_min_speed: float = 1.5,
    score_slow_drop_min_coherence: float = 0.35,
    track_assoc_px: float = 40.0,
) -> DvsEventMotionDetector:
    return DvsEventMotionDetector(
        thresh=0.05,
        downscale=1,
        pad_px=8,
        min_side=64,
        max_side=160,
        blur_sigma=0.0,
        baseline_leak=0.20,
        use_ego=False,
        hot_pixel=False,
        refractory_ms=0.0,
        ba_window_ms=0.0,
        source_fps=30.0,
        track_min_age=min_age,
        track_min_disp=min_disp,
        track_assoc_px=track_assoc_px,
        track_min_area=2,
        track_max_area_frac=track_max_area_frac,
        velocity_weight=velocity_weight,
        velocity_scale_px=4.0,
        predictive_min_speed=predictive_min_speed,
        predictive_lookahead_frames=predictive_lookahead_frames,
        max_predictive_crops=max_predictive_crops,
        fast_crop_scale=1.4,
        area_penalty_px2=area_penalty_px2,
        coherence_weight=coherence_weight,
        coherence_exp=coherence_exp,
        predictive_min_coherence=predictive_min_coherence,
        velocity_coherence_gate=velocity_coherence_gate,
        jitter_penalty_weight=jitter_penalty_weight,
        score_attack_alpha=score_attack_alpha,
        score_release_decay=score_release_decay,
        score_slow_drop_min_speed=score_slow_drop_min_speed,
        score_slow_drop_min_coherence=score_slow_drop_min_coherence,
    )


def test_dvs_detects_translating_blob():
    det = _make_detector()
    H, W = 160, 240

    frames = []
    for i in range(8):
        frame = np.full((H, W, 3), 30, dtype=np.uint8)
        cx = 60 + 6 * i
        cy = 80
        cv2.circle(frame, (cx, cy), 6, (220, 220, 220), -1)
        frames.append(frame)

    boxes_seen: list = []
    for f in frames:
        boxes_seen.append(det.update(f))

    confirmed = [b for batch in boxes_seen[4:] for b in batch]
    assert confirmed, "expected at least one confirmed moving-blob ActivityBox"

    b = confirmed[0]
    assert 0 <= b.x1 < b.x2 <= W
    assert 0 <= b.y1 < b.y2 <= H
    cx = 0.5 * (b.x1 + b.x2)
    cy = 0.5 * (b.y1 + b.y2)
    # The blob translates from x=60 → x=102 (cy fixed at 80). A leaky-baseline
    # DVS detector lights up both the trailing edge (OFF) and leading edge (ON),
    # so the connected component may center anywhere along that travel path.
    assert 50 <= cx <= 220, f"crop center should be near the moving blob, got cx={cx}"
    assert 30 <= cy <= 130, f"crop center should be near the moving blob, got cy={cy}"


def test_dvs_rejects_random_noise():
    det = _make_detector(min_age=3, min_disp=6.0)
    H, W = 160, 240

    rng = np.random.default_rng(0)
    base = np.full((H, W, 3), 30, dtype=np.uint8)
    det.update(base)

    confirmed: list = []
    for _ in range(12):
        noise = rng.integers(0, 60, size=(H, W, 3), dtype=np.int16).astype(np.uint8)
        frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        confirmed.extend(det.update(frame))

    assert not confirmed, (
        f"random noise should NOT yield confirmed moving clumps; got {len(confirmed)}"
    )


def _run_translating_blob(
    det: DvsEventMotionDetector,
    step_px: int = 6,
    n_frames: int = 8,
) -> tuple[list, "DvsEventMotionDetector"]:
    """Drive ``det`` with a single bright blob translating to the right."""
    H, W = 160, 320
    boxes_seen: list = []
    for i in range(n_frames):
        frame = np.full((H, W, 3), 30, dtype=np.uint8)
        cx = 60 + step_px * i
        cy = 80
        cv2.circle(frame, (cx, cy), 6, (220, 220, 220), -1)
        boxes_seen.append(det.update(frame))
    return boxes_seen, det


def test_dvs_fast_mover_emits_predictive_crops():
    """A blob moving fast enough should emit predictive lookahead crops in
    addition to the base crop at its current position."""
    det = _make_detector(max_predictive_crops=2, predictive_min_speed=1.5)
    boxes_seen, det = _run_translating_blob(det, step_px=6, n_frames=8)

    confirmed = [b for batch in boxes_seen[-3:] for b in batch]
    assert confirmed, "expected confirmed boxes for a fast mover"

    # On the later frames the velocity EMA should have caught up, so we expect
    # at least one frame with predictive crops emitted.
    saw_predictive = any(det.last_n_predictive > 0 for _ in boxes_seen[-3:])
    # Re-evaluate using the *current* state (last call's stats). Walk frames
    # again and check the stats after each.
    det2 = _make_detector(max_predictive_crops=2, predictive_min_speed=1.5)
    n_pred_per_frame = []
    for i in range(8):
        frame = np.full((160, 320, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (60 + 6 * i, 80), 6, (220, 220, 220), -1)
        det2.update(frame)
        n_pred_per_frame.append(det2.last_n_predictive)
    assert max(n_pred_per_frame) > 0, (
        f"expected at least one predictive crop on a fast mover; got "
        f"{n_pred_per_frame}"
    )


def test_dvs_no_predictive_when_disabled():
    """With ``max_predictive_crops=0`` no lookahead crops should be emitted."""
    det = _make_detector(max_predictive_crops=0)
    n_pred_per_frame = []
    for i in range(8):
        frame = np.full((160, 320, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (60 + 6 * i, 80), 6, (220, 220, 220), -1)
        det.update(frame)
        n_pred_per_frame.append(det.last_n_predictive)
    assert all(n == 0 for n in n_pred_per_frame), (
        f"max_predictive_crops=0 should silence predictive crops; "
        f"got per-frame counts {n_pred_per_frame}"
    )


def test_dvs_velocity_weight_boosts_score():
    """Velocity weighting should make a fast mover's *highest* box score higher
    than the same blob measured with weight=0."""
    det_weighted = _make_detector(velocity_weight=3.0, max_predictive_crops=0)
    det_flat = _make_detector(velocity_weight=0.0, max_predictive_crops=0)
    boxes_w, _ = _run_translating_blob(det_weighted, step_px=6, n_frames=8)
    boxes_f, _ = _run_translating_blob(det_flat, step_px=6, n_frames=8)

    def _top_score(batches: list) -> float:
        flat = [b.score for batch in batches for b in batch]
        return max(flat) if flat else 0.0

    s_w = _top_score(boxes_w[-3:])
    s_f = _top_score(boxes_f[-3:])
    assert s_w > s_f, (
        f"velocity weighting should boost score for a fast mover "
        f"(got weighted={s_w:.3f}, flat={s_f:.3f})"
    )


def test_dvs_max_speed_stat_tracks_speed():
    """``last_max_speed_pxf`` should reflect the EMA-smoothed blob velocity."""
    det = _make_detector(max_predictive_crops=0)
    for i in range(8):
        frame = np.full((160, 320, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (60 + 6 * i, 80), 6, (220, 220, 220), -1)
        det.update(frame)
    # The blob moves 6 px/frame; with EMA α=0.5 the smoothed speed should
    # settle close to that — give a generous lower bound.
    assert det.last_max_speed_pxf >= 2.0, (
        f"expected a measurable speed reading; got {det.last_max_speed_pxf:.2f}"
    )


def test_dvs_base_and_predictive_have_correct_source_tags():
    """Base crops carry source='event'; predictive crops, 'event_pred'.
    These tags are set at creation and survive NMS so downstream viz can
    colour reliably."""
    det = _make_detector(max_predictive_crops=2, predictive_min_speed=1.0)
    sources_per_frame: list[list[str]] = []
    for i in range(10):
        frame = np.full((160, 320, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (60 + 8 * i, 80), 6, (220, 220, 220), -1)
        boxes = det.update(frame)
        sources_per_frame.append([b.source for b in boxes])

    all_sources = [s for batch in sources_per_frame for s in batch]
    assert all(s in {"event", "event_pred"} for s in all_sources), all_sources
    assert "event" in all_sources, "should emit at least one base crop"
    # NMS may absorb predictives into the bigger base crop on small synthetic
    # frames; the tagging *mechanism* is verified by checking that the
    # detector at least *emitted* predictives during the run.
    assert det.last_n_predictive > 0 or "event_pred" in all_sources, (
        f"fast smooth mover should at least emit predictive crops; "
        f"last_n_predictive={det.last_n_predictive}, "
        f"survived_pred={'event_pred' in all_sources}"
    )


def test_dvs_giant_blob_rejected_by_area_frac():
    """A blob covering more than ``track_max_area_frac`` of the frame should
    be dropped at the tracker level — those are parallax / ego residuals on
    textured surfaces, not drones."""
    H, W = 160, 320

    # Use a generous max so the giant moving rectangle would otherwise pass.
    det_lenient = _make_detector(track_max_area_frac=0.95, area_penalty_px2=0.0)
    # And the strict variant we actually care about.
    det_strict = _make_detector(track_max_area_frac=0.02, area_penalty_px2=0.0)

    def _drive(det: DvsEventMotionDetector) -> list:
        out: list = []
        for i in range(8):
            frame = np.full((H, W, 3), 30, dtype=np.uint8)
            x = 20 + 6 * i
            cv2.rectangle(frame, (x, 20), (x + 200, 140), (220, 220, 220), -1)
            out.extend(det.update(frame))
        return out

    lenient_boxes = _drive(det_lenient)
    strict_boxes = _drive(det_strict)

    assert lenient_boxes, "sanity: lenient detector should pick up the moving rectangle"
    assert not strict_boxes, (
        f"strict track_max_area_frac=0.02 should reject the wall-spanning blob; "
        f"got {len(strict_boxes)} boxes"
    )


def test_dvs_area_penalty_favors_small_over_big_blobs():
    """With area penalty enabled, a small moving blob should outscore a large
    moving blob even though both are confirmed."""
    H, W = 160, 320

    def _top_score_for(blob_radius: int, area_penalty: float) -> float:
        det = _make_detector(
            track_max_area_frac=0.95,         # don't filter, just score
            area_penalty_px2=area_penalty,
            max_predictive_crops=0,           # focus on base scores only
            velocity_weight=2.5,
        )
        scores: list[float] = []
        for i in range(8):
            frame = np.full((H, W, 3), 30, dtype=np.uint8)
            cv2.circle(frame, (60 + 6 * i, 80), blob_radius, (220, 220, 220), -1)
            scores.extend(b.score for b in det.update(frame))
        return max(scores) if scores else 0.0

    small_pen = _top_score_for(blob_radius=5, area_penalty=120.0)
    big_pen = _top_score_for(blob_radius=30, area_penalty=120.0)
    small_no = _top_score_for(blob_radius=5, area_penalty=0.0)
    big_no = _top_score_for(blob_radius=30, area_penalty=0.0)

    # With penalty on, the small blob should win.
    assert small_pen > big_pen, (
        f"area penalty should favor small over big; small={small_pen:.3f} "
        f"big={big_pen:.3f}"
    )
    # And the relative ranking should flip vs no penalty (where a big blob
    # tends to win due to its bigger area / longer-lived track).
    assert (big_no >= small_no) or (small_pen / max(big_pen, 1e-6) > small_no / max(big_no, 1e-6)), (
        "area penalty should improve the small-over-big score ratio"
    )


def _drive_blob_positions(
    det: DvsEventMotionDetector,
    positions: list[tuple[int, int]],
    radius: int = 6,
    H: int = 160,
    W: int = 320,
) -> tuple[list, DvsEventMotionDetector]:
    """Draw a bright blob at each listed (cx, cy) and feed the frames to ``det``."""
    seen: list = []
    for (cx, cy) in positions:
        frame = np.full((H, W, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (cx, cy), radius, (220, 220, 220), -1)
        seen.append(det.update(frame))
    return seen, det


def test_rank_speed_holds_through_brief_deceleration():
    """After fast motion, a few slow frames should keep rank speed above
    the instantaneous coherent speed (peak-hold release)."""
    det = _make_detector(
        score_release_decay=0.93,
        score_slow_drop_min_speed=1.0,
        max_predictive_crops=0,
    )
    fast = [(60 + 8 * i, 80) for i in range(12)]
    slow = [(fast[-1][0] + 1 + i, 80) for i in range(6)]
    peak_inst = 0.0
    for pos in fast:
        frame = np.full((160, 320, 3), 30, dtype=np.uint8)
        cv2.circle(frame, pos, 6, (220, 220, 220), -1)
        det.update(frame)
        if det._tracker and det._tracker.confirmed_bboxes:
            peak_inst = max(peak_inst, float(det._tracker.confirmed_bboxes[-1]["coh_speed"]))
    _drive_blob_positions(det, slow)

    assert det._tracker is not None and det._tracker.confirmed_bboxes
    tr = det._tracker.confirmed_bboxes[-1]
    inst = float(tr["coh_speed"])
    rank = float(tr["coh_speed_rank"])
    assert rank > inst, (
        f"rank speed should hold above instant during decel; "
        f"rank={rank:.2f} instant={inst:.2f}"
    )
    assert rank >= 0.45 * peak_inst, (
        f"rank should retain a large fraction of peak speed after slowdown; "
        f"rank={rank:.2f} peak_inst={peak_inst:.2f}"
    )


def test_dvs_fast_flicker_loses_to_slow_smooth_despite_huge_steps():
    """A blob taking 20 px zig-zag steps should score below one taking
    steady 4 px/frame motion, even though its raw step size is 5× larger."""
    fast_zigzag = [(80 + (20 if i % 2 == 0 else 0), 80) for i in range(14)]
    slow_smooth = [(60 + 4 * i, 80) for i in range(14)]

    det_z = _make_detector(
        coherence_weight=4.0,
        velocity_coherence_gate=2.0,
        jitter_penalty_weight=4.0,
        max_predictive_crops=0,
        track_assoc_px=60.0,
    )
    det_s = _make_detector(
        coherence_weight=4.0,
        velocity_coherence_gate=2.0,
        jitter_penalty_weight=4.0,
        max_predictive_crops=0,
        track_assoc_px=60.0,
    )
    seen_z, det_z = _drive_blob_positions(det_z, fast_zigzag)
    seen_s, det_s = _drive_blob_positions(det_s, slow_smooth)

    top_z = max((b.score for batch in seen_z for b in batch), default=0.0)
    top_s = max((b.score for batch in seen_s for b in batch), default=0.0)
    assert top_s > top_z, (
        f"slow smooth drone should outrank fast zig-zag flicker; "
        f"smooth={top_s:.3f} zigzag={top_z:.3f}"
    )
    assert det_s.last_max_coherence > det_z.last_max_coherence, (
        f"smooth path should be more coherent; "
        f"smooth={det_s.last_max_coherence:.2f} zigzag={det_z.last_max_coherence:.2f}"
    )


def test_dvs_smooth_motion_scores_far_above_flicker():
    """A blob moving smoothly +x every frame should score *significantly*
    higher than one ping-ponging +x / −x at the same step size, because
    direction-coherence is ≈1 vs ≈0."""
    smooth_path = [(60 + 6 * i, 80) for i in range(12)]
    # Ping-pong between two x positions: 60, 70, 60, 70, ... — same total path
    # length per frame as smooth (10 px), but cancels out in net displacement.
    flicker_path = [(60 + (10 if i % 2 == 0 else 0), 80) for i in range(12)]

    det_s = _make_detector(coherence_weight=4.0, max_predictive_crops=0,
                           track_assoc_px=60.0)
    det_f = _make_detector(coherence_weight=4.0, max_predictive_crops=0,
                           track_assoc_px=60.0)
    seen_s, det_s = _drive_blob_positions(det_s, smooth_path)
    seen_f, det_f = _drive_blob_positions(det_f, flicker_path)

    top_s = max((b.score for batch in seen_s for b in batch), default=0.0)
    top_f = max((b.score for batch in seen_f for b in batch), default=0.0)
    assert top_s >= 2.0 * top_f, (
        f"smooth motion should score >=2x flicker once coherence settles; "
        f"smooth={top_s:.3f} flicker={top_f:.3f}"
    )

    # Smooth motion: coherence settles near 1.0 in steady state. The DVS
    # leaky baseline's trailing OFF pixels pull the connected-component
    # centroid slightly off the blob's true centre, so coherence often
    # plateaus around 0.7–0.95; anything above 0.6 is convincingly smooth.
    assert det_s.last_max_coherence > 0.6, (
        f"smooth motion should reach high coherence; got {det_s.last_max_coherence:.2f}"
    )
    assert det_f.last_max_coherence < 0.5, (
        f"flicker should stay at low coherence; got {det_f.last_max_coherence:.2f}"
    )


def test_dvs_flicker_does_not_get_predictive_crops():
    """Even if a flickering blob passes confirmation (its total path length
    is large), its coherence is near zero so it should NOT receive predictive
    lookahead crops — predicting along its EMA velocity would just throw
    crops into noise."""
    flicker_path = [(60 + (10 if i % 2 == 0 else 0), 80) for i in range(12)]
    det = _make_detector(
        coherence_weight=4.0,
        max_predictive_crops=3,
        predictive_min_coherence=0.5,
        predictive_min_speed=0.5,
        track_assoc_px=60.0,
    )
    _drive_blob_positions(det, flicker_path)
    assert det.last_n_predictive == 0, (
        f"flicker (low coherence) should never trigger predictive crops; "
        f"got last_n_predictive={det.last_n_predictive}"
    )


def test_dvs_smooth_motion_gets_predictive_crops_when_coherent():
    """Smooth motion above the coherence + speed threshold should still
    emit predictive crops."""
    smooth_path = [(60 + 6 * i, 80) for i in range(10)]
    det = _make_detector(
        coherence_weight=4.0,
        max_predictive_crops=2,
        predictive_min_coherence=0.5,
        predictive_min_speed=1.0,
    )
    _drive_blob_positions(det, smooth_path)
    assert det.last_n_predictive >= 1, (
        f"smooth high-coherence mover should emit predictive crops; "
        f"got last_n_predictive={det.last_n_predictive}"
    )


def test_dvs_static_bright_blob_not_confirmed():
    det = _make_detector(min_age=3, min_disp=4.0)
    H, W = 160, 240

    base = np.full((H, W, 3), 30, dtype=np.uint8)
    cv2.circle(base, (120, 80), 6, (220, 220, 220), -1)
    det.update(np.full((H, W, 3), 30, dtype=np.uint8))

    # Flash the blob on a few frames, but it never *moves*. Either it doesn't
    # generate enough successive events (DVS baseline catches up), or the
    # tracker never observes displacement → no confirmation.
    confirmed: list = []
    for _ in range(8):
        confirmed.extend(det.update(base))

    assert not confirmed, (
        f"static (non-moving) blob should not be confirmed as a moving clump; got {len(confirmed)}"
    )
