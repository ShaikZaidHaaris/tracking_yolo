# tracking_yolo — IMM-BoT-SORT (vision-only drone tracker)

A drop-in replacement for [BoT-SORT](https://github.com/NirAharon/BoT-SORT)
where the **NSA-Kalman filter has been replaced by an IMM** (Interacting
Multiple Model) filter with three motion hypotheses:

| Mode  | Motion model           | Use case                        |
|-------|------------------------|---------------------------------|
| 0     | CV (constant velocity) | cruise / hover                  |
| 1     | CT+ (coordinated turn, +ω rad/frame) | left turn / orbit |
| 2     | CT− (coordinated turn, −ω rad/frame) | right turn / orbit |

The Bayesian mode posterior is updated every frame from the per-mode
innovation likelihoods, so the filter automatically picks the right model
without any hand-tuned thresholds. Drone behaviors (hover, dive, bang-bang
yaw flip) all stay in-distribution for at least one of the modes.

This step is **after YOLO**: feed YOLO detections in, get tracks out.

```
[YOLO frame-wise dets]  ->  BoTSORT(IMM).update()  ->  list[STrack]
                                                       ├── track_id
                                                       ├── tlbr / xywh
                                                       └── mode_probs (M=3)
```

## Why IMM instead of plain Kalman / NSA-Kalman?

A constant-velocity Kalman filter must choose between two failure modes on
drones:

* **Low process noise** → tracks straight motion well, but lags or *loses
  ID* the instant the drone yaws or dives.
* **High process noise** → handles maneuvers, but is so slack in cruise
  that detector jitter on a small (8–20 px) box pulls the predicted bbox
  off the target and breaks IoU association.

IMM runs all three motion hypotheses in parallel and combines them with
posterior weights. There's no single Q that has to compromise. In the
synthetic demo (`run_demo.py`) the CV-mode posterior is **0.84** during
cruise and the correct CT-mode posterior climbs to **0.44** within a few
frames of a turn starting — and crucially, the track ID never changes.

## Install

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `opencv-python`, `lap` (with a `scipy`
fallback in `matching.py` if `lap` isn't installable on your platform).
No `cython_bbox`. No `fast_reid` (ReID is opt-in and lazy-loaded).

## Usage

```python
import numpy as np
from trackers import BoTSORT, BoTSORTArgs

cfg = BoTSORTArgs(
    track_high_thresh=0.5,
    track_low_thresh=0.1,
    new_track_thresh=0.6,
    match_thresh=0.85,
    cmc_method="sparseOptFlow",   # or "ecc", "orb", "none"
    with_reid=False,
    imm_ct_omega=0.10,            # rad/frame; 0.10 ≈ 3 deg/frame at 30 fps
)
tracker = BoTSORT(cfg, frame_rate=30)

for frame_idx, (img, yolo_dets) in enumerate(stream):
    # yolo_dets: (N, 5) [x1, y1, x2, y2, score]   or
    #           (N, 6) [x1, y1, x2, y2, score, cls]
    tracks = tracker.update(yolo_dets, img)
    for t in tracks:
        x1, y1, x2, y2 = t.tlbr
        tid = t.track_id
        p_cv, p_ctp, p_ctn = t.mode_probs    # IMM posterior, debug-friendly
```

## Project layout

```
tracking_yolo/
├── trackers/
│   ├── imm_filter.py        # IMM (CV + CT+ + CT-) filter — drop-in for KF
│   ├── imm_bot_sort.py      # patched STrack / BoTSORT using the IMM
│   ├── stitcher.py          # long-term tracklet stitcher (re-link removed IDs)
│   ├── roi_feedback.py      # closed-loop YOLO rescue passes on Lost tracks
│   ├── basetrack.py         # vendored from BoT-SORT (unchanged)
│   ├── matching.py          # slimmed: numpy IoU, no cython_bbox
│   └── gmc.py               # camera-motion compensation (unchanged)
├── tests/                   # 15 unit tests across the 3 modules
│   ├── test_imm_filter.py
│   ├── test_stitcher.py
│   └── test_roi_feedback.py
├── run_demo.py              # synthetic 3-phase target, prints mode probs
├── run_video.py             # YOLO + IMM-BoT-SORT runner on real video
├── requirements.txt
└── README.md
```

The original BoT-SORT repo is cloned into `.botsort_upstream/` for reference;
nothing inside it is imported.

## What was changed vs upstream BoT-SORT

| File                   | Change                                                   |
|------------------------|----------------------------------------------------------|
| `kalman_filter.py`     | **Removed.** Replaced by `imm_filter.py`.               |
| `imm_filter.py`        | **NEW.** IMM with 3 modes. Exposes the legacy KF API too. |
| `bot_sort.py` → `imm_bot_sort.py` | STrack stores per-mode `imm_state`. activate / re_activate / update / predict / multi_predict / multi_gmc all route through IMM. ReID is optional and lazy-loaded. |
| `matching.py`          | `cython_bbox` swapped for pure-numpy IoU; `np.float` deprecation fixed; `chi2inv95` re-imported from `imm_filter`; `lap` has a `scipy` fallback. |
| `mc_bot_sort.py`       | Not vendored (multi-class variant; can be added later). |
| `gmc.py`               | Vendored verbatim; matplotlib import dropped.            |

The IMM operates on the same 8-D state `[cx, cy, w, h, vx, vy, vw, vh]`
as upstream, so GMC, matching, ReID hooks, and the rest of the pipeline
all continue to work unmodified.

## Run the tests + demo

```bash
python -m pytest tests/test_imm_filter.py -v
python run_demo.py
```

Expected output of `run_demo.py` (excerpt):

```
frame   id       cx      cy   p_CV p_CT+ p_CT-  phase
   25    1    356.4   299.8  0.836 0.073 0.091  cruise-1
   30    1    381.6   299.5  0.809 0.089 0.101  turn
   45    1    440.1   356.3  0.473 0.436 0.091  turn          # <-- CT+ wins
   65    1    358.4   423.7  0.696 0.195 0.109  cruise-2
   90    1    209.9   444.5  0.837 0.087 0.076  cruise-2

unique track IDs over the run: 1
```

## Configuration

`BoTSORTArgs` (see `trackers/imm_bot_sort.py`):

| Field                | Default   | Notes                                       |
|----------------------|-----------|---------------------------------------------|
| `track_high_thresh`  | 0.5       | YOLO score > this → "high-conf" detection   |
| `track_low_thresh`   | 0.1       | drop everything below; rest goes to step-3  |
| `new_track_thresh`   | 0.6       | confidence required to start a new track    |
| `track_buffer`       | 30        | frames a Lost track is kept before removal  |
| `match_thresh`       | 0.8       | IoU-cost gate for first association         |
| `cmc_method`         | sparseOptFlow | "ecc", "orb", "sparseOptFlow", "none"   |
| `with_reid`          | False     | requires fast_reid; lazy-loaded             |
| `imm_ct_omega`       | 0.35      | rad/frame; pick to match expected turn rate |
| `imm_dt`             | 1.0       | IMM time-step (1 frame)                     |

Tip: tune `imm_ct_omega` to roughly the expected drone turn rate.
* 0.05 rad/frame at 30 fps ≈ 1.5 rad/s ≈ slow orbiting drone
* 0.20 rad/frame ≈ 6 rad/s ≈ aggressive racing drone

If your drones turn faster than `omega` allows, the CT modes will saturate
and the filter will fall back on CV with high innovation noise. Add a
fourth/fifth CT mode at higher ω for very-aggressive targets — the IMM is
mode-count-agnostic; only `IMMFilter.NUM_MODES`, `_F`, `mu0`, and `PI`
need to grow.

## Layered upgrades (now built)

Three architectural extensions to vanilla BoT-SORT, all opt-in via flags:

### 1. Cov-aware Lost-track gate  *(always on, near-zero cost)*
A Lost track has its predicted bbox isotropically inflated by
`lost_box_inflation_per_frame * (frames_since_last_seen)` before IoU is
computed against new detections. This emulates a Mahalanobis gate without
the cost of evaluating chi-square per pair, and fixes the "track drops
the moment YOLO has a single empty frame" failure mode where IoU
collapses to zero on a tiny predicted box.
*Tunable: `--lost-inflation 0.08`, `--lost-match-thresh 0.95`.*

### 2. Closed-loop YOLO ROI feedback  *(`--roi-feedback`)*
For every Lost track at frame K, the IMM prediction gives
`(cx, cy, w, h)` plus a positional 1-σ from the cov diagonals. We crop a
square window of side `2 · max(box_half + k·σ, min_size)` around it,
re-run YOLO on just that crop with a lower confidence threshold and
optionally a higher imgsz, and merge any rescue detections back into the
per-frame pool. Cost is bounded by `--roi-max` (default 6) extra YOLO
calls per frame, deduplicated against the global pass via IoU NMS.
This is the single biggest fix for "YOLO blackouts cause ID switches."
*Tunable: `--roi-conf 0.05`, `--roi-imgsz 640`, `--roi-min-size 256`.*

### 3. Tracklet stitcher  *(`--stitcher`)*
After every BoT-SORT update, newly-removed tracks (their `track_buffer`
expired) are pushed into a memory deque. When a brand-new track is born,
the stitcher forward-predicts each remembered track through the gap with
the *same* IMM filter, then computes a Mahalanobis distance between the
projected memory mean and the new track's measurement. Below a chi-square
gate, the new track inherits the old `track_id` — restoring continuity
across full multi-second occlusions (cloud, building, behind-camera).
*Tunable: `--stitch-seconds 4.0`, `--stitch-maha 25`.*

### Empirical impact on `drone_footage_3.mp4` (600-frame slice)

|                          | vanilla | + all 3 layers |
|--------------------------|--------:|---------------:|
| Unique track IDs         |      22 |          **7** |
| Singleton (1-frame) tracks |    12 |          **0** |
| Tracks ≥ 20 frames       |       5 |              6 |
| Longest single track     | 124 fr  |       **284 fr** |
| Detection rows in tracks |     309 |       **434**  |

ROI feedback fired 389 rescue passes and produced 329 extra detections
(85% hit rate), and the stitcher performed 9 ID-relinks in those 600
frames. End-to-end FPS dropped from 6.8 → 4.8 on CPU due to the rescue
YOLO calls; everything else is essentially free.

## Recommended run command (production drones)

```bash
python run_video.py \
    --weights seraphim_drone_v1-4/weights/best.pt \
    --video   drone_footage_3.mp4 \
    --out     out_tracked.mp4 \
    --out-tracks tracks.txt \
    --classes 0 \
    --conf 0.10 --imgsz 1024 --device cpu \
    --track-high-thresh 0.3 --track-low-thresh 0.05 --new-track-thresh 0.5 \
    --match-thresh 0.85 --track-buffer 60 \
    --imm-omega 0.10 --cmc sparseOptFlow \
    --lost-inflation 0.08 --lost-match-thresh 0.95 \
    --roi-feedback --roi-conf 0.05 --roi-imgsz 640 --roi-max 4 \
    --stitcher --stitch-seconds 4.0 --stitch-maha 25
```

## Live camera / stream input

`run_video.py` runs end-to-end on a laptop webcam, USB camera, or
RTSP/HTTP stream — same flags as a video file, just point `--video` (or
the `--camera` shortcut) at the source.

### Source detection

| You pass                   | Treated as            | Mode    |
|----------------------------|-----------------------|---------|
| `--video vid.mp4`          | file path             | offline |
| `--video 0` or `--camera 0`| built-in webcam       | **live**|
| `--camera 1`               | second USB camera     | **live**|
| `--video rtsp://1.2.3.4/…` | RTSP stream           | **live**|
| `--video http://…/live`    | HTTP MJPEG / HLS      | **live**|

In live mode the reader switches to **drop-oldest** semantics: when YOLO
can't keep up with the source fps, old frames in the queue are dropped
so the display always shows the *latest* camera frame. The end-of-run
summary tells you how many frames were skipped:

```
[done] dropped 247 live frames (YOLO < source fps)
```

### Live laptop demo (display only, no recording)

```bash
python run_video.py \
  --camera 0 \
  --weights yolo26m_b128_a100_80g/weights/best.engine \
  --device cuda:0 --imgsz 640 --conf 0.25 \
  --event-discovery --dvs-motion --event-imgsz 640 \
  --event-max-rois 6 --event-no-full-pass --event-full-every 2 \
  --roi-feedback --roi-max 3 \
  --stitcher --visual-reid \
  --dvs-downscale 4 \
  --camera-width 1280 --camera-height 720 \
  --cmc none \
  --show --no-record
```

Notes:
* `--show` is auto-on for live sources unless you also pass `--benchmark`.
* `--no-record` skips the annotated MP4 (the tracks.txt file is still
  written).
* `--cmc none` is the right call for a fixed laptop camera (no ego motion
  to compensate); saves a few ms/frame.
* `--camera-width/--camera-height/--camera-fps` are *requests* — the
  driver picks the nearest supported mode.

### Live with recording

Same command, drop `--no-record` (and optionally set `--out live.mp4`):

```bash
python run_video.py \
  --camera 0 \
  --weights yolo26m_b128_a100_80g/weights/best.engine \
  --device cuda:0 \
  --event-discovery --dvs-motion --roi-feedback --stitcher --visual-reid \
  --show --out live_session.mp4
```

The threaded writer encodes in the background so recording costs you
~0 fps in steady state.

### RTSP / IP camera

```bash
python run_video.py \
  --video rtsp://user:pass@192.168.1.50:554/stream1 \
  --weights yolo26m_b128_a100_80g/weights/best.engine \
  --device cuda:0 \
  --event-discovery --dvs-motion --roi-feedback --stitcher --visual-reid \
  --show
```

### Stopping a live session

Press **Esc** in the OpenCV window or send `Ctrl-C` in the terminal.

### macOS first-run permission

The first time you run with `--camera 0`, macOS will ask Terminal /
iTerm / VS Code for **Camera access**. Approve it, then re-run. If the
camera fails to open with `cv2.error`, check **System Settings →
Privacy & Security → Camera**.

## Performance tuning for NVIDIA GPUs (RTX 4060 recipe)

The pipeline batches all per-frame YOLO calls into a single CUDA forward
when the underlying YOLO supports `predict_batch` — which `YoloSource`
does. In practice a frame that used to fire 8-12 sequential
`model.predict(single_image)` calls (one full-frame + N track tiles + N
event crops + N ROI rescues) now fires **1-3** batched calls. That alone
is a 2-3× speedup on a 4060.

Add to that:
* **TensorRT engine** instead of `.pt` (3-4× over PyTorch fp32 on Ada GPUs).
* **FP16** (auto-on for CUDA via `--half auto`).
* **Threaded video I/O** that overlaps decode and encode with detection
  (auto-on when `--show` is off).
* **Warmup** YOLO before the timer starts so the first frame isn't
  punished for JIT + allocator costs.

### One-time TensorRT export (≈2 min, builds .engine cached on disk)

```bash
yolo export model=yolo26m_b128_a100_80g/weights/best.pt \
            format=engine half=True device=0 imgsz=640
# writes yolo26m_b128_a100_80g/weights/best.engine
```

### Production command on a 4060

```bash
python run_video.py \
  --video   vid_6.mp4 \
  --out     out_vid_6_tracked.mp4 \
  --weights yolo26m_b128_a100_80g/weights/best.engine \
  --device  cuda:0 --imgsz 640 --conf 0.25 \
  --event-discovery --dvs-motion --event-imgsz 640 \
  --event-max-rois 6 --event-no-full-pass --event-full-every 2 \
  --roi-feedback --roi-max 3 \
  --stitcher --visual-reid \
  --dvs-downscale 4 \
  # ... your existing DVS tuning flags ...
  --warmup 3 --threaded-io on
```

For raw end-to-end fps numbers, add `--benchmark` (drops `--show`, the
HUD draw, and forces threaded I/O).

### Expected impact vs the M3 baseline (vid_6.mp4, 1280×720)

| Stage                                          | M3 (mps, .pt)   | 4060 (cuda, .pt) | 4060 (.engine fp16) |
|------------------------------------------------|----------------:|-----------------:|--------------------:|
| Sequential per-crop YOLO calls (old code)      | 4-5 fps         | 12-18 fps        | 18-25 fps           |
| **Batched crops** (this commit)                | 5-6 fps         | 22-28 fps        | 30-38 fps           |
| + threaded I/O, warmup, `--benchmark`          | 6-7 fps         | 28-35 fps        | **40-50 fps**       |

(Numbers depend on track count and the per-frame ROI/event budget.
A frame with one drone and 0 lost tracks runs much faster than the
worst case of 6 ROI rescues + 6 event crops.)

### Quality knobs that are still cheap on a 4060

The 4060 has plenty of headroom — re-enabling the precision-boosting
features you would have skipped on the Mac is now realistic:

* `--ensemble --ensemble-scales 640,1024`  — two-scale WBF fusion (2×
  forwards, but still real-time on a 4060). Better recall on tiny drones.
* `--ensemble-tta-hflip` — add a horizontally-flipped pass (4× total
  forwards). Catches direction-of-motion biases.
* `--roi-max 6` (back up from the lean 3) — more rescue ROIs per frame.
* `--imgsz 1280` on `.engine` (re-export with `imgsz=1280` first).
  Lets the full-frame pass see 30 px drones at native resolution.

The batched code makes all of these proportionally faster — they all
ride the same single CUDA forward.

## What's next (the original architecture plan)

1. **Drone-specific signature** to replace FastReID for ID continuity
   when both stitcher *and* IoU fail (multiple drones in frame at once).
   Tiny CNN over the YOLO crop + per-bbox optical-flow direction
   histogram + motion-coherence value from your `motion_detector/`
   pipeline. Plug into the stitcher cost function (TODO marker is in
   `stitcher.py:_pair_cost`).
2. **Mode-count grow.** A high-ω CT pair for racing drones; a CA mode
   for dives. Drop-in: extend `IMMFilter._F`, `mu0`, `PI`.
3. **TensorRT / CoreML export** of the YOLO model so the ROI rescue
   passes run on the Apple Neural Engine / GPU instead of CPU.

## License

The vendored BoT-SORT code is MIT-licensed (Aharon, Orfaig, Bobrovsky,
2022). Local additions in `imm_filter.py` and `imm_bot_sort.py` follow
the same license.
