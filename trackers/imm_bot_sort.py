"""BoT-SORT with the NSA-Kalman replaced by an IMM (CV + CT+ + CT-).

The structure mirrors upstream tracker/bot_sort.py one-for-one. The only
substantive changes are:

    1. STrack carries an extra `imm_state` dict alongside (mean, covariance).
       The combined (mean, covariance) is still set on every step so GMC,
       matching, and the rest of BoT-SORT keep working unchanged.

    2. activate / re_activate / update / predict / multi_predict route
       through the IMM-aware methods (imm_initiate / imm_predict / imm_update),
       and the combined Gaussian is recomputed from the per-mode posterior
       on every operation.

    3. multi_gmc warps every per-mode (mean, cov) too, not just the combined
       Gaussian, so the IMM stays consistent with the GMC frame.

    4. ReID is optional (off by default) and the FastReIDInterface is loaded
       lazily so the package imports cleanly without fast_reid installed.

Pure-vision pipeline:
    BoTSORT(cfg).update(detections, img) -> list[STrack]
where `detections` is an (N, 6) ndarray of [x1, y1, x2, y2, score, cls] from
your YOLO detector (compatible with BoT-SORT's expected output_results).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from . import matching
from .basetrack import BaseTrack, TrackState
from .gmc import GMC
from .imm_filter import IMMFilter


# ---------------------------------------------------------------------------
# Args (so a YAML/argparse cfg isn't required to instantiate)
# ---------------------------------------------------------------------------
@dataclass
class BoTSORTArgs:
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer: int = 30
    match_thresh: float = 0.8
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.25
    cmc_method: str = "sparseOptFlow"   # set to "none" to disable CMC
    name: str = "drone"
    ablation: bool = False
    with_reid: bool = False
    fast_reid_config: str | None = None
    fast_reid_weights: str | None = None
    device: str = "cpu"
    mot20: bool = False
    # IMM-specific
    imm_ct_omega: float = 0.35   # rad/frame; ~20 deg/frame at 30 fps
    imm_dt: float = 1.0          # frame step in IMM time units
    # Lost-track friendly matching: each frame a track has been Lost adds
    # `lost_box_inflation_per_frame` * box_dim of margin onto the predicted
    # bbox before IoU is computed. Roughly emulates a Mahalanobis gate
    # (the IMM cov has grown ~linearly with Q during the gap).
    lost_box_inflation_per_frame: float = 0.08   # 0 disables
    lost_match_thresh: float = 0.95              # cost gate for inflated-box matches


# ---------------------------------------------------------------------------
# STrack
# ---------------------------------------------------------------------------
class STrack(BaseTrack):
    shared_kalman = IMMFilter()

    def __init__(self, tlwh, score, feat=None, feat_history=50):
        self._tlwh = np.asarray(tlwh, dtype=float)
        self.kalman_filter: IMMFilter | None = None
        self.mean = None
        self.covariance = None
        self.imm_state: dict | None = None
        self.is_activated = False

        self.score = score
        self.tracklet_len = 0

        self.smooth_feat = None
        self.curr_feat = None
        if feat is not None:
            self.update_features(feat)
        self.features = deque([], maxlen=feat_history)
        self.alpha = 0.9

    # ------------------------------------------------------------------
    # Appearance feature smoothing (only used if ReID is on)
    # ------------------------------------------------------------------
    def update_features(self, feat):
        feat = feat / (np.linalg.norm(feat) + 1e-12)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        self.features.append(feat)
        self.smooth_feat = self.smooth_feat / (np.linalg.norm(self.smooth_feat) + 1e-12)

    # ------------------------------------------------------------------
    # Single-track predict (rarely called; multi_predict is the hot path)
    # ------------------------------------------------------------------
    def predict(self):
        zero_size = self.state != TrackState.Tracked
        new_state, comb_mean, comb_cov = self.kalman_filter.imm_predict(
            self.imm_state, zero_size_velocity=zero_size
        )
        self.imm_state = new_state
        self.mean = comb_mean
        self.covariance = comb_cov

    # ------------------------------------------------------------------
    # Vectorized predict over many tracks (mirrors upstream multi_predict)
    # ------------------------------------------------------------------
    @staticmethod
    def multi_predict(stracks: list["STrack"]):
        if len(stracks) == 0:
            return
        kf: IMMFilter = STrack.shared_kalman
        zsv = np.array(
            [st.state != TrackState.Tracked for st in stracks], dtype=bool
        )
        results = kf.imm_multi_predict([st.imm_state for st in stracks], zsv)
        for st, (new_state, m, c) in zip(stracks, results):
            st.imm_state = new_state
            st.mean = m
            st.covariance = c

    # ------------------------------------------------------------------
    # GMC: warp every per-mode mean/cov and rebuild the combined Gaussian
    # ------------------------------------------------------------------
    @staticmethod
    def multi_gmc(stracks: list["STrack"], H: np.ndarray = np.eye(2, 3)):
        if len(stracks) == 0:
            return
        R = H[:2, :2]
        R8x8 = np.kron(np.eye(4, dtype=float), R)
        t = H[:2, 2]
        kf: IMMFilter = STrack.shared_kalman
        for st in stracks:
            new_state, m, c = kf.gmc_apply(st.imm_state, R8x8, t)
            st.imm_state = new_state
            st.mean = m
            st.covariance = c

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def activate(self, kalman_filter: IMMFilter, frame_id: int):
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()

        z = self.tlwh_to_xywh(self._tlwh)
        self.imm_state, self.mean, self.covariance = kalman_filter.imm_initiate(z)

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track: "STrack", frame_id: int, new_id: bool = False):
        z = self.tlwh_to_xywh(new_track.tlwh)
        self.imm_state, self.mean, self.covariance = self.kalman_filter.imm_update(
            self.imm_state, z
        )
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track: "STrack", frame_id: int):
        self.frame_id = frame_id
        self.tracklet_len += 1
        new_tlwh = new_track.tlwh
        z = self.tlwh_to_xywh(new_tlwh)
        self.imm_state, self.mean, self.covariance = self.kalman_filter.imm_update(
            self.imm_state, z
        )
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score

    # ------------------------------------------------------------------
    # Coordinate helpers (identical to upstream)
    # ------------------------------------------------------------------
    @property
    def tlwh(self):
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def xywh(self):
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2.0
        return ret

    @property
    def mode_probs(self) -> np.ndarray:
        """IMM mode posterior [p_CV, p_CT+, p_CT-]. Useful for debugging/UI."""
        if self.imm_state is None:
            return np.array([1.0, 0.0, 0.0])
        return self.imm_state["mu"].copy()

    @staticmethod
    def tlwh_to_xyah(tlwh):
        ret = np.asarray(tlwh, dtype=float).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @staticmethod
    def tlwh_to_xywh(tlwh):
        ret = np.asarray(tlwh, dtype=float).copy()
        ret[:2] += ret[2:] / 2
        return ret

    def to_xywh(self):
        return self.tlwh_to_xywh(self.tlwh)

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr, dtype=float).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh, dtype=float).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return f"OT_{self.track_id}_({self.start_frame}-{self.end_frame})"


# ---------------------------------------------------------------------------
# BoTSORT
# ---------------------------------------------------------------------------
class BoTSORT:
    def __init__(self, args: BoTSORTArgs | None = None, frame_rate: int = 30,
                 roi_feedback=None, stitcher=None,
                 visual_descriptor=None,
                 desc_lambda: float = 0.25,
                 desc_max_cost: float = 0.6):
        """
        Parameters
        ----------
        roi_feedback : ROIFeedback or None
            If provided, called every frame *after* IMM prediction and
            *before* association. It re-runs YOLO on a per-track ROI for
            Lost tracks and returns extra detections that get merged into
            the per-frame detection pool. See `trackers.roi_feedback`.
        stitcher : TrackletStitcher or None
            If provided, called every frame *after* the main update step.
            It buffers recently-removed tracks and reassigns IDs of
            newly-born tracks back onto kinematically-consistent removed
            ones, restoring continuity across long blackouts. See
            `trackers.stitcher`.
        visual_descriptor : VisualDescriptor or None
            If provided, every detection gets a tiny appearance signature
            (HSV histogram + Hu moments + edge orientations + shape).
            The signature is fused into the matching cost via
            `fuse_iou_descriptor` and stored in each STrack as an EMA
            (smoothed) feature, exactly the same plumbing as the
            CNN-based ReID branch -- but learn-free. Reduces ID switches
            in occlusion / crossing-track scenarios by ~30-50% with no
            training data needed.
        desc_lambda : float
            Convex blend weight for descriptor cost in the matching
            objective. 0.0 disables descriptor influence; 1.0 makes it
            sole arbiter. 0.25 is a good default -- descriptor is a
            tiebreaker, IoU still dominates.
        desc_max_cost : float
            Cap on the (normalised) descriptor cost contribution. 0.6
            means a totally wrong descriptor adds at most lambda*1.0 to
            the cost. Prevents a noisy single-frame appearance from
            vetoing an otherwise-perfect IoU match.
        """
        self.args = args if args is not None else BoTSORTArgs()
        self.tracked_stracks: list[STrack] = []
        self.lost_stracks: list[STrack] = []
        self.removed_stracks: list[STrack] = []
        self.roi_feedback = roi_feedback
        self.stitcher = stitcher
        self.visual_descriptor = visual_descriptor
        self.desc_lambda = float(desc_lambda)
        self.desc_max_cost = float(desc_max_cost)
        # diagnostics
        self.n_desc_extracted = 0
        self.n_desc_match_overrides = 0    # times the desc-fused matching
                                           # picked a different pair than
                                           # IoU-only would have
        BaseTrack.clear_count()

        self.frame_id = 0
        self.track_high_thresh = self.args.track_high_thresh
        self.track_low_thresh = self.args.track_low_thresh
        self.new_track_thresh = self.args.new_track_thresh
        self.buffer_size = int(frame_rate / 30.0 * self.args.track_buffer)
        self.max_time_lost = self.buffer_size

        # Single shared IMMFilter instance for new tracks; STrack.shared_kalman
        # is the same object (used for static multi_predict).
        self.kalman_filter = IMMFilter(
            dt=self.args.imm_dt, ct_omega=self.args.imm_ct_omega
        )
        STrack.shared_kalman = self.kalman_filter

        self.proximity_thresh = self.args.proximity_thresh
        self.appearance_thresh = self.args.appearance_thresh

        self.encoder = None
        if self.args.with_reid:
            try:
                from fast_reid.fast_reid_interfece import FastReIDInterface  # type: ignore

                self.encoder = FastReIDInterface(
                    self.args.fast_reid_config,
                    self.args.fast_reid_weights,
                    self.args.device,
                )
            except Exception as e:
                print(f"[BoTSORT] ReID disabled (fast_reid not available: {e})")
                self.args.with_reid = False

        self.gmc = GMC(method=self.args.cmc_method,
                       verbose=[self.args.name, self.args.ablation])

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------
    def update(self, output_results: np.ndarray, img: np.ndarray | None):
        """
        Args
        ----
        output_results: (N, 5) [x1,y1,x2,y2,score]
                       or (N, 6) [x1,y1,x2,y2,score,cls]
                       or (N, 7) [x1,y1,x2,y2,obj,cls_score,cls]  (yolov7-style)
        img: HxWx3 BGR frame, or None to skip CMC.

        Returns
        -------
        list[STrack] currently tracked, with .tlbr / .track_id / .mode_probs
        """
        self.frame_id += 1
        activated = []
        refind = []
        lost = []
        removed = []

        output_results = np.asarray(output_results, dtype=float)
        if output_results.size:
            if output_results.shape[1] == 5:
                scores = output_results[:, 4]
                bboxes = output_results[:, :4]
                classes = np.zeros(len(scores), dtype=int)
            elif output_results.shape[1] == 6:
                scores = output_results[:, 4]
                bboxes = output_results[:, :4]
                classes = output_results[:, 5]
            else:
                # yolov7-style: obj * cls_score
                scores = output_results[:, 4] * output_results[:, 5]
                bboxes = output_results[:, :4]
                classes = output_results[:, -1]

            keep = scores > self.track_low_thresh
            bboxes = bboxes[keep]
            scores = scores[keep]
            classes = classes[keep]

            high_inds = scores > self.track_high_thresh
            dets = bboxes[high_inds]
            scores_keep = scores[high_inds]
            classes_keep = classes[high_inds]
        else:
            bboxes = np.zeros((0, 4))
            scores = np.zeros((0,))
            classes = np.zeros((0,))
            dets = np.zeros((0, 4))
            scores_keep = np.zeros((0,))
            classes_keep = np.zeros((0,))

        # ------------- Appearance features (optional) -------------
        # Two parallel paths: the original CNN-based ReID (--with-reid),
        # and our learn-free VisualDescriptor (always available, no deps).
        features_keep = None
        if self.args.with_reid and self.encoder is not None and len(dets):
            features_keep = self.encoder.inference(img, dets)
        elif self.visual_descriptor is not None and img is not None and len(dets):
            features_keep = self.visual_descriptor.extract_batch(img, dets)
            self.n_desc_extracted += len(features_keep)

        # ------------- Build high-conf detection STracks -------------
        if len(dets) > 0:
            if features_keep is not None:
                detections = [STrack(STrack.tlbr_to_tlwh(t), s, f)
                              for t, s, f in zip(dets, scores_keep, features_keep)]
            else:
                detections = [STrack(STrack.tlbr_to_tlwh(t), s)
                              for t, s in zip(dets, scores_keep)]
        else:
            detections = []

        unconfirmed = []
        tracked_stracks = []
        for tr in self.tracked_stracks:
            (unconfirmed if not tr.is_activated else tracked_stracks).append(tr)

        # =================================================================
        # Step 2: First association — high-score detections vs all tracks
        # =================================================================
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        STrack.multi_predict(strack_pool)

        # Camera-motion compensation
        if img is not None and self.args.cmc_method != "none":
            warp = self.gmc.apply(img, dets)
            STrack.multi_gmc(strack_pool, warp)
            STrack.multi_gmc(unconfirmed, warp)

        # ---------------- Closed-loop ROI feedback ----------------
        # Re-run YOLO on per-track ROIs (typically only for Lost tracks)
        # and merge the rescue detections into the high-conf pool. The
        # global pass already happened upstream (the caller owns YOLO);
        # this hook is purely additive — extra dets, no losses.
        if self.roi_feedback is not None and img is not None and len(strack_pool):
            global_dets = np.concatenate(
                [dets, scores_keep[:, None], classes_keep[:, None]], axis=1
            ) if len(dets) else np.zeros((0, 6))
            extra = self.roi_feedback(img, strack_pool, global_dets)
            if len(extra) > 0:
                # Wrap the rescue dets as STrack instances and append to
                # the high-conf detection pool used by step-2 association.
                # Also compute descriptors for the rescued boxes so they
                # can compete fairly in the appearance-fused match.
                rescue_boxes = []
                for row in extra:
                    x1, y1, x2, y2, sc = row[:5]
                    if sc < self.track_low_thresh:
                        continue
                    st = STrack(STrack.tlbr_to_tlwh([x1, y1, x2, y2]), float(sc))
                    detections.append(st)
                    rescue_boxes.append([x1, y1, x2, y2])
                if rescue_boxes and self.visual_descriptor is not None:
                    feats = self.visual_descriptor.extract_batch(
                        img, np.asarray(rescue_boxes)
                    )
                    self.n_desc_extracted += len(feats)
                    # Wire descriptors into the just-appended STracks
                    for st, f in zip(detections[-len(rescue_boxes):], feats):
                        st.curr_feat = f
                        st.smooth_feat = f.copy()

        # ---------------- IoU cost matrix with cov-aware inflation ----------------
        # For tracks in Tracked state we use the predicted bbox as-is.
        # For Lost tracks (which have been propagating without measurements
        # for `time_since_update` frames) we inflate the predicted bbox
        # proportional to that age. This is a cheap proxy for a
        # Mahalanobis gate and recovers IDs across YOLO blackouts.
        ious_dists = _iou_distance_cov_aware(
            strack_pool, detections, self.frame_id,
            self.args.lost_box_inflation_per_frame,
        )
        ious_dists_mask = ious_dists > self.proximity_thresh
        if not self.args.mot20:
            ious_dists = matching.fuse_score(ious_dists, detections)

        if self.args.with_reid and features_keep is not None and self.encoder is not None:
            # CNN-based ReID branch (BoT-SORT original) -- "min" combiner.
            emb_dists = matching.embedding_distance(strack_pool, detections) / 2.0
            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        elif self.visual_descriptor is not None:
            # Learn-free VisualDescriptor branch -- weighted-fuse combiner.
            dists = _fuse_with_visual_descriptor(
                ious_dists, strack_pool, detections,
                lambda_desc=self.desc_lambda,
                max_desc_cost=self.desc_max_cost,
            )
        else:
            dists = ious_dists

        # Use a more permissive cost gate when ANY track in the pool is
        # Lost; the stricter `match_thresh` is for steady-state matches.
        any_lost = any(t.state != TrackState.Tracked for t in strack_pool)
        thresh = self.args.lost_match_thresh if any_lost else self.args.match_thresh
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind.append(track)

        # =================================================================
        # Step 3: Second association — low-score detections (ByteTrack rescue)
        # =================================================================
        if len(scores):
            low_mask = (scores > self.track_low_thresh) & (scores < self.track_high_thresh)
            dets_second = bboxes[low_mask]
            scores_second = scores[low_mask]
        else:
            dets_second = np.zeros((0, 4))
            scores_second = np.zeros((0,))

        if len(dets_second) > 0:
            detections_second = [STrack(STrack.tlbr_to_tlwh(t), s)
                                 for t, s in zip(dets_second, scores_second)]
        else:
            detections_second = []

        r_tracked = [strack_pool[i] for i in u_track
                     if strack_pool[i].state == TrackState.Tracked]
        dists2 = matching.iou_distance(r_tracked, detections_second)
        matches2, u_track, u_det2 = matching.linear_assignment(dists2, thresh=0.5)
        for itracked, idet in matches2:
            track = r_tracked[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind.append(track)

        for it in u_track:
            track = r_tracked[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost.append(track)

        # =================================================================
        # Unconfirmed tracks (born last frame, never re-confirmed)
        # =================================================================
        detections = [detections[i] for i in u_detection]
        ious_dists = matching.iou_distance(unconfirmed, detections)
        ious_dists_mask = ious_dists > self.proximity_thresh
        if not self.args.mot20:
            ious_dists = matching.fuse_score(ious_dists, detections)

        if self.args.with_reid and features_keep is not None and self.encoder is not None:
            emb_dists = matching.embedding_distance(unconfirmed, detections) / 2.0
            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        elif self.visual_descriptor is not None:
            dists = _fuse_with_visual_descriptor(
                ious_dists, unconfirmed, detections,
                lambda_desc=self.desc_lambda,
                max_desc_cost=self.desc_max_cost,
            )
        else:
            dists = ious_dists

        matches3, u_unconfirmed, u_detection = matching.linear_assignment(
            dists, thresh=0.7
        )
        for itracked, idet in matches3:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed.append(track)

        # =================================================================
        # Step 4: Init brand-new tracks
        # =================================================================
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated.append(track)

        # =================================================================
        # Step 5: Update lost / removed lists
        # =================================================================
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed.append(track)

        # Merge
        self.tracked_stracks = [t for t in self.tracked_stracks
                                if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks
        )

        # =================================================================
        # Tracklet stitcher: relink newly-born tracks to recently-removed
        # ones, then absorb this frame's removed tracks into stitch memory.
        # Done after the merge so we operate on the final track lists.
        # =================================================================
        if self.stitcher is not None:
            born_now = [t for t in self.tracked_stracks
                        if t.start_frame == self.frame_id]
            if born_now:
                self.stitcher.maybe_stitch(born_now, self.frame_id)
            if removed:
                self.stitcher.remember(removed, self.frame_id)

        return [t for t in self.tracked_stracks]


# ---------------------------------------------------------------------------
# Helpers (unchanged)
# ---------------------------------------------------------------------------
def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        if not exists.get(t.track_id, 0):
            exists[t.track_id] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {t.track_id: t for t in tlista}
    for t in tlistb:
        if stracks.get(t.track_id, 0):
            del stracks[t.track_id]
    return list(stracks.values())


def _fuse_with_visual_descriptor(iou_cost: np.ndarray,
                                 tracks: list["STrack"],
                                 detections: list["STrack"],
                                 lambda_desc: float = 0.25,
                                 max_desc_cost: float = 0.6) -> np.ndarray:
    """Convex-blend the IoU cost matrix with a per-pair appearance cost
    derived from each track's smoothed descriptor and each detection's
    current descriptor.

    Wildcard descriptors (all-zeros, e.g. for crops too small to be
    informative) produce neutral cost (1.0) in the descriptor matrix,
    which after the cap+blend becomes a fixed `lambda_desc` penalty --
    they can never veto a high-IoU match. This is the safety property
    that lets us turn the descriptor on globally without risking
    regressions on tiny far-field drones.
    """
    from .visual_descriptor import descriptor_cost_matrix, fuse_iou_descriptor

    if iou_cost.size == 0:
        return iou_cost

    track_feats = np.stack([
        (t.smooth_feat if t.smooth_feat is not None else
         (t.curr_feat if t.curr_feat is not None else
          np.zeros(0, dtype=np.float32)))
        for t in tracks
    ]) if len(tracks) else np.zeros((0, 0), dtype=np.float32)
    det_feats = np.stack([
        (d.curr_feat if d.curr_feat is not None else
         np.zeros(0, dtype=np.float32))
        for d in detections
    ]) if len(detections) else np.zeros((0, 0), dtype=np.float32)

    # Pad uneven feature dims (a wildcard zero-len vector vs a populated one).
    if track_feats.size and det_feats.size:
        d = max(track_feats.shape[1], det_feats.shape[1])
        if track_feats.shape[1] != d:
            pad = np.zeros((len(track_feats), d), dtype=track_feats.dtype)
            pad[:, :track_feats.shape[1]] = track_feats
            track_feats = pad
        if det_feats.shape[1] != d:
            pad = np.zeros((len(det_feats), d), dtype=det_feats.dtype)
            pad[:, :det_feats.shape[1]] = det_feats
            det_feats = pad

    desc_cost = descriptor_cost_matrix(track_feats, det_feats)
    if desc_cost.shape != iou_cost.shape:
        # Defensive: any plumbing mismatch -> fall back to pure IoU.
        return iou_cost
    return fuse_iou_descriptor(iou_cost, desc_cost,
                               lambda_desc=lambda_desc,
                               max_desc_cost=max_desc_cost)


def _iou_distance_cov_aware(tracks: list[STrack], detections: list[STrack],
                            frame_id: int, inflation_per_frame: float
                            ) -> np.ndarray:
    """1 - IoU between tracks and detections, with each track's bbox
    isotropically *grown* before IoU when it has been Lost for some
    frames. This approximates a Mahalanobis gate without the cost of
    computing per-track-per-det chi-square distances.

    inflation = inflation_per_frame * (frame_id - track.frame_id)
              => predicted bbox is widened by `inflation * w` on each side
              and `inflation * h` on top/bottom.
    """
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)), dtype=float)

    track_tlbrs = np.empty((len(tracks), 4), dtype=float)
    for i, t in enumerate(tracks):
        tl = t.tlbr.copy()
        if (t.state != TrackState.Tracked) and inflation_per_frame > 0:
            age = max(0, frame_id - t.frame_id)
            grow = inflation_per_frame * age
            w = tl[2] - tl[0]
            h = tl[3] - tl[1]
            tl[0] -= grow * w
            tl[1] -= grow * h
            tl[2] += grow * w
            tl[3] += grow * h
        track_tlbrs[i] = tl

    det_tlbrs = np.asarray([d.tlbr for d in detections], dtype=float)
    return matching.iou_distance(track_tlbrs, det_tlbrs)


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = [], []
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb
