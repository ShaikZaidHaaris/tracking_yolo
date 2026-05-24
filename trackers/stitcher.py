"""Tracklet stitcher — long-term re-identification across full occlusions.

Why this exists
---------------
BoT-SORT (and ByteTrack) keep a Lost track alive only for `track_buffer`
frames. After that, the track is Removed and any future detection of the
same drone gets a new ID. That's an ID-switch that a human watching the
video would never make: when a drone disappears behind a cloud / building
for 3 seconds and reappears in a kinematically-plausible place, it's
obviously the same drone.

This module gives that "human-level" continuity. After every BoT-SORT
update step:

    1. `remember(removed_tracks, frame_id)` — newly-removed tracks
       (those that just expired the track_buffer or were marked dead) get
       pushed onto a memory deque, along with their final IMM state.

    2. `maybe_stitch(new_tracks, frame_id)` — for every track born this
       frame, check the memory: if a removed track's predicted position at
       this frame is within a Mahalanobis ball around the new track's
       initial position (and the time gap is short enough), reassign the
       new track's `track_id` and `imm_state` from the remembered one.
       The "fresh" track continues, but with the original ID restored.

The stitching cost is dominated by `imm_predict` extrapolation forward
through the gap; we cap memory size and time horizon to keep this O(small).

The module is detector-agnostic and ReID-free; it relies purely on
kinematic consistency. Adding an appearance/signature term later is one
more cost-matrix axis — see the comment in `_pair_cost`.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass

import numpy as np

from .imm_filter import IMMFilter


@dataclass
class _Memory:
    """One slot in the stitch memory."""
    track_id: int
    last_frame: int
    last_imm_state: dict          # deep-copied at remember time
    last_velocity: np.ndarray     # cached for fast cone-checks


class TrackletStitcher:
    """Post-association step: relink newly-born tracks to recently-removed ones.

    Parameters
    ----------
    imm_filter : IMMFilter
        The same IMMFilter instance the tracker uses (so we predict with
        the same modes / Q / transition matrix).
    fps : int
        Frame rate of the source video. Used only to convert
        `memory_seconds` into frames.
    memory_seconds : float
        How far back (wall-clock) we keep removed tracks for stitching.
    max_predictions : int
        Hard cap on how many forward `imm_predict` steps we'll ever do
        from a memory entry per stitch query. Bounds worst-case latency.
    max_mahalanobis : float
        Stitch is only accepted if the squared Mahalanobis distance from
        the projected memory mean to the new track's birth position is
        below this. 12.59 = chi-square 0.95 quantile with 4 dof.
    min_track_age : int
        New tracks below this age (frames since their birth) aren't
        attempted; lets the IMM settle on the new track first.
    velocity_required : bool
        If True, memory entries whose final velocity magnitude is below
        `velocity_eps` are skipped (a hovering target's "predicted
        position" is just where it disappeared, which causes spurious
        long-range stitches when an unrelated drone enters that point).
    velocity_eps : float
        Pixels/frame; only used when `velocity_required` is True.
    """

    def __init__(
        self,
        imm_filter: IMMFilter,
        fps: int = 30,
        memory_seconds: float = 5.0,
        max_predictions: int = 200,
        max_mahalanobis: float = 12.59,    # chi2 95% with 4 dof
        min_track_age: int = 0,
        velocity_required: bool = False,
        velocity_eps: float = 0.5,
    ) -> None:
        self.kf = imm_filter
        self.fps = fps
        self.memory_seconds = memory_seconds
        self.max_predictions = max_predictions
        self.max_maha = max_mahalanobis
        self.min_track_age = min_track_age
        self.velocity_required = velocity_required
        self.velocity_eps = velocity_eps

        self._mem: deque[_Memory] = deque()
        self.n_stitches = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def remember(self, removed_tracks: list, frame_id: int) -> None:
        """Push newly-removed tracks into the stitch memory."""
        for t in removed_tracks:
            if t.imm_state is None:
                continue
            self._mem.append(
                _Memory(
                    track_id=t.track_id,
                    last_frame=t.frame_id,
                    last_imm_state=copy.deepcopy(t.imm_state),
                    last_velocity=np.asarray(t.mean[4:6], dtype=float).copy(),
                )
            )
        self._trim(frame_id)

    def maybe_stitch(self, new_tracks: list, frame_id: int) -> int:
        """Reassign IDs of `new_tracks` to memory entries when consistent.

        Returns the number of stitches performed this call.
        """
        self._trim(frame_id)
        if not self._mem or not new_tracks:
            return 0

        candidates = list(self._mem)
        N = len(new_tracks)
        M = len(candidates)
        cost = np.full((N, M), np.inf, dtype=float)

        for j, mem in enumerate(candidates):
            gap = frame_id - mem.last_frame
            if gap <= 0:
                continue
            steps = min(gap, self.max_predictions)
            if self.velocity_required:
                if np.linalg.norm(mem.last_velocity) < self.velocity_eps:
                    continue

            # Forward-predict the IMM through the gap (and ONLY the gap).
            # Walking `steps` predict iterations brings us from the state
            # at `last_frame` to the state at `last_frame + steps`. The
            # new track was born at `frame_id == last_frame + gap`, so
            # this is exactly the right horizon when steps == gap.
            state = mem.last_imm_state
            mean_proj = cov_proj = None
            for _ in range(steps):
                state, mean_proj, cov_proj = self.kf.imm_predict(
                    state, zero_size_velocity=False
                )
            if mean_proj is None or cov_proj is None:
                continue
            # Project to measurement space
            H = self.kf._H
            R = self.kf._measurement_noise(mean_proj)
            mean_z = H @ mean_proj
            cov_z = H @ cov_proj @ H.T + R
            # Adapt to position-only matching when boxes are tiny: use the
            # full 4-D measurement (cx, cy, w, h) so size mismatch costs too.

            for i, new in enumerate(new_tracks):
                if frame_id - new.start_frame < self.min_track_age:
                    continue
                z = np.asarray(new.mean[:4], dtype=float)
                cost[i, j] = self._pair_cost(z, mean_z, cov_z)

        if not np.isfinite(cost).any():
            return 0

        # Greedy assignment is fine here (small N, M), and we want to keep
        # the cheapest stitch per side. Simpler than running LAPJV again.
        used_new = set()
        used_mem = set()
        order = np.dstack(np.unravel_index(np.argsort(cost.ravel()), cost.shape))[0]
        n_stitched = 0
        for i, j in order:
            if cost[i, j] > self.max_maha:
                break
            if i in used_new or j in used_mem:
                continue
            used_new.add(i)
            used_mem.add(j)
            n_stitched += 1
            self._apply_stitch(new_tracks[i], candidates[j])

        # Remove stitched memory entries from the deque (preserve order).
        if used_mem:
            stitched_ids = {candidates[j].track_id for j in used_mem}
            self._mem = deque(m for m in self._mem
                              if m.track_id not in stitched_ids)

        self.n_stitches += n_stitched
        return n_stitched

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    @property
    def memory_size(self) -> int:
        return len(self._mem)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _pair_cost(self, z: np.ndarray, mean_z: np.ndarray,
                   cov_z: np.ndarray) -> float:
        """Squared Mahalanobis distance between new-birth measurement and
        memory's projected measurement distribution."""
        d = z - mean_z
        try:
            sol = np.linalg.solve(cov_z, d)
        except np.linalg.LinAlgError:
            return np.inf
        # Future hook: return alpha * mahalanobis + (1 - alpha) * (1 - cosine_sim(reid_a, reid_b))
        return float(d @ sol)

    def _apply_stitch(self, new_track, mem: _Memory) -> None:
        """Reassign the new track's ID to `mem.track_id`. The IMM state
        from `mem` is *not* restored — we keep the new track's freshly-
        initialized state so the new measurements' velocity is honored
        (the drone may have changed direction during the gap). Restoring
        the old IMM state here would re-introduce the stale velocity that
        caused the original drop.
        """
        new_track.track_id = mem.track_id
        # Retain provenance so we can debug / log stitches.
        new_track.start_frame = mem.last_frame  # treat the run as continuous

    def _trim(self, frame_id: int) -> None:
        """Drop memory entries older than memory_seconds."""
        cutoff = frame_id - int(self.memory_seconds * self.fps)
        while self._mem and self._mem[0].last_frame < cutoff:
            self._mem.popleft()
