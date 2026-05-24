"""
IMM (Interacting Multiple Model) filter for BoT-SORT.

Drop-in replacement for tracker.kalman_filter.KalmanFilter. Public API matches
the original KF (initiate / predict / multi_predict / project / update /
gating_distance) plus IMM-aware variants (imm_initiate / imm_predict /
imm_multi_predict / imm_update) that the patched STrack in imm_bot_sort.py
calls directly.

State (matches BoT-SORT exactly):
    x = [cx, cy, w, h, vx, vy, vw, vh]^T          (8-D)
Measurement:
    z = [cx, cy, w, h]^T                           (4-D)

Modes (M = 3):
    0 : CV   - constant velocity, low process noise
    1 : CT+  - coordinated turn, +omega rad/frame
    2 : CT-  - coordinated turn, -omega rad/frame

Why IMM and not plain CV?
    Drones do hover, dive, and bang-bang yaw flips. A single CV (or CV-with-
    inflated-Q) filter either lags the maneuver (low Q) or is so noisy in
    cruise that it loses small targets to detector jitter (high Q). IMM runs
    all three hypotheses in parallel and the posterior over modes
    automatically picks the right model per frame. No hand-tuned thresholds.

Per-track storage layout (an "ImmState" dict on each STrack):
    {
        "means": (M, 8) float64 - per-mode posterior mean
        "covs":  (M, 8, 8)      - per-mode posterior covariance
        "mu":    (M,)           - mode posterior probabilities, sums to 1
    }
The combined (mean, cov) used by GMC / matching / output is computed lazily
from the per-mode state; we also write it back to STrack.mean / .covariance
so the rest of BoT-SORT keeps working without any changes.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg


# ---------------------------------------------------------------------------
# Chi-square 0.95 quantile table (re-exported so tracker.matching keeps working)
# ---------------------------------------------------------------------------
chi2inv95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919,
}


# ---------------------------------------------------------------------------
# Helper: numerically-stable CT transition block on (cx, cy, vx, vy)
# ---------------------------------------------------------------------------
def _ct_block(omega: float, dt: float = 1.0) -> np.ndarray:
    """Return the 4x4 coordinated-turn transition on [cx, cy, vx, vy].

    Uses the 4th-order Taylor expansion when |omega*dt| is tiny so we don't
    divide by zero when omega -> 0 (which happens whenever a CT branch is
    weighted out and pulled back via mixing).
    """
    w = float(omega)
    if abs(w * dt) < 1e-4:
        # Taylor: sin(wdt)/w ≈ dt(1 - (wdt)^2/6),
        # (1-cos(wdt))/w ≈ wdt^2/2,
        # cos(wdt)≈1-(wdt)^2/2, sin(wdt)≈wdt
        s_w = dt * (1.0 - (w * dt) ** 2 / 6.0)
        c_w = (w * dt ** 2) / 2.0
        cos_ = 1.0 - 0.5 * (w * dt) ** 2
        sin_ = w * dt
    else:
        s_w = np.sin(w * dt) / w
        c_w = (1.0 - np.cos(w * dt)) / w
        cos_ = np.cos(w * dt)
        sin_ = np.sin(w * dt)

    return np.array(
        [
            [1.0, 0.0,  s_w, -c_w],
            [0.0, 1.0,  c_w,  s_w],
            [0.0, 0.0, cos_, -sin_],
            [0.0, 0.0, sin_,  cos_],
        ],
        dtype=np.float64,
    )


def _embed_ct_into_8x8(ct4: np.ndarray, dt: float) -> np.ndarray:
    """Embed a 4x4 (cx,cy,vx,vy) CT block into the 8-D BoT-SORT state.

    Indices in the 8-D state:
        0=cx 1=cy 2=w 3=h 4=vx 5=vy 6=vw 7=vh
    For (w,h) we use plain CV - object size doesn't rotate.
    """
    F = np.eye(8, dtype=np.float64)
    # Position-velocity block (cx,cy,vx,vy)
    idx = [0, 1, 4, 5]
    for i, ii in enumerate(idx):
        for j, jj in enumerate(idx):
            F[ii, jj] = ct4[i, j]
    # Size CV block (w += dt*vw, h += dt*vh)
    F[2, 6] = dt
    F[3, 7] = dt
    return F


def _cv_8x8(dt: float) -> np.ndarray:
    """Plain constant-velocity 8x8 transition."""
    F = np.eye(8, dtype=np.float64)
    F[0, 4] = dt
    F[1, 5] = dt
    F[2, 6] = dt
    F[3, 7] = dt
    return F


# ---------------------------------------------------------------------------
# IMM filter
# ---------------------------------------------------------------------------
class IMMFilter:
    """Drop-in for BoT-SORT's KalmanFilter, internally an IMM with 3 modes.

    The legacy KF API methods (initiate/predict/update/multi_predict/project/
    gating_distance) collapse to the CV mode so any code that is unaware of
    IMM (e.g. tracker.matching.gate_cost_matrix) keeps working unchanged.
    The patched STrack in imm_bot_sort.py uses the imm_* variants instead;
    those carry the full per-mode posterior.

    Process / measurement noise reuses BoT-SORT's state-relative weighting
    (so MOTA on standard datasets stays comparable). CT modes get a slightly
    higher velocity noise to absorb the residual model mismatch.
    """

    NUM_MODES = 3

    def __init__(
        self,
        dt: float = 1.0,
        ct_omega: float = 0.35,
        # Markov mode-transition matrix: rows are "from", columns "to".
        # Default sticks to CV but allows fast jumps into a CT branch when a
        # turn starts; CT branches are slightly self-sticky so a sustained
        # turn isn't continuously diluted by CV.
        transition: np.ndarray | None = None,
        # Reuse BoT-SORT's hack: noise std as a fraction of current size.
        std_weight_position: float = 1.0 / 20.0,
        std_weight_velocity: float = 1.0 / 160.0,
        ct_velocity_noise_scale: float = 2.5,
        initial_mode_probs: np.ndarray | None = None,
    ) -> None:
        self.dt = dt
        self.ct_omega = ct_omega
        self._std_weight_position = std_weight_position
        self._std_weight_velocity = std_weight_velocity
        self._ct_vel_scale = ct_velocity_noise_scale

        if transition is None:
            transition = np.array(
                [
                    [0.94, 0.03, 0.03],   # from CV
                    [0.10, 0.85, 0.05],   # from CT+
                    [0.10, 0.05, 0.85],   # from CT-
                ],
                dtype=np.float64,
            )
        self.PI = np.asarray(transition, dtype=np.float64)
        assert self.PI.shape == (self.NUM_MODES, self.NUM_MODES)
        # Row-stochastic check (with tolerance).
        assert np.allclose(self.PI.sum(axis=1), 1.0), "Mode transition rows must sum to 1"

        if initial_mode_probs is None:
            initial_mode_probs = np.array([0.8, 0.1, 0.1], dtype=np.float64)
        self.mu0 = np.asarray(initial_mode_probs, dtype=np.float64)
        self.mu0 = self.mu0 / self.mu0.sum()

        # Cached transition matrices (computed once at construction).
        self._F = np.stack(
            [
                _cv_8x8(self.dt),
                _embed_ct_into_8x8(_ct_block(+self.ct_omega, self.dt), self.dt),
                _embed_ct_into_8x8(_ct_block(-self.ct_omega, self.dt), self.dt),
            ],
            axis=0,
        )  # (M, 8, 8)

        # Measurement matrix H: z = H x (selects [cx,cy,w,h])
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0
        self._H[3, 3] = 1.0

    # -----------------------------------------------------------------
    # Noise builders (state-relative, BoT-SORT style)
    # -----------------------------------------------------------------
    def _process_noise(self, mean: np.ndarray, mode: int) -> np.ndarray:
        """Q_mode for current state. CV uses BoT-SORT's defaults; CT+/CT-
        inflate the velocity-noise track to absorb model mismatch.
        """
        wp, hp = abs(mean[2]) + 1e-6, abs(mean[3]) + 1e-6
        sp = self._std_weight_position
        sv = self._std_weight_velocity
        if mode != 0:
            sv = sv * self._ct_vel_scale

        std = np.array(
            [
                sp * wp, sp * hp, sp * wp, sp * hp,    # pos noise
                sv * wp, sv * hp, sv * wp, sv * hp,    # vel noise
            ],
            dtype=np.float64,
        )
        return np.diag(std ** 2)

    def _measurement_noise(self, mean: np.ndarray) -> np.ndarray:
        wp, hp = abs(mean[2]) + 1e-6, abs(mean[3]) + 1e-6
        sp = self._std_weight_position
        std = np.array([sp * wp, sp * hp, sp * wp, sp * hp], dtype=np.float64)
        return np.diag(std ** 2)

    # -----------------------------------------------------------------
    # Combined output  (combine per-mode posterior into a single Gaussian)
    # -----------------------------------------------------------------
    @staticmethod
    def _combine(means: np.ndarray, covs: np.ndarray, mu: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Bar-Shalom moment-matching: combine M mode Gaussians into one."""
        M = means.shape[0]
        m = (mu[:, None] * means).sum(axis=0)
        diff = means - m[None, :]                # (M, 8)
        spread = np.einsum("m,mi,mj->ij", mu, diff, diff)
        c = (mu[:, None, None] * covs).sum(axis=0) + spread
        return m, c

    # -----------------------------------------------------------------
    # IMM-aware methods (used by patched STrack)
    # -----------------------------------------------------------------
    def imm_initiate(self, measurement: np.ndarray
                     ) -> tuple[dict, np.ndarray, np.ndarray]:
        """Create a brand-new track from a single measurement (cx, cy, w, h)."""
        mean_pos = np.asarray(measurement, dtype=np.float64)
        mean = np.concatenate([mean_pos, np.zeros(4, dtype=np.float64)])

        sp = self._std_weight_position
        sv = self._std_weight_velocity
        std = np.array(
            [
                2 * sp * mean_pos[2], 2 * sp * mean_pos[3],
                2 * sp * mean_pos[2], 2 * sp * mean_pos[3],
                10 * sv * mean_pos[2], 10 * sv * mean_pos[3],
                10 * sv * mean_pos[2], 10 * sv * mean_pos[3],
            ],
            dtype=np.float64,
        )
        cov = np.diag(std ** 2)

        means = np.tile(mean[None, :], (self.NUM_MODES, 1))
        covs = np.tile(cov[None, :, :], (self.NUM_MODES, 1, 1))
        mu = self.mu0.copy()

        state = {"means": means, "covs": covs, "mu": mu}
        comb_mean, comb_cov = self._combine(means, covs, mu)
        return state, comb_mean, comb_cov

    def imm_predict(self, state: dict, zero_size_velocity: bool = False
                    ) -> tuple[dict, np.ndarray, np.ndarray]:
        """One IMM cycle without a measurement (mixing + per-mode predict)."""
        means = state["means"].copy()
        covs = state["covs"].copy()
        mu = state["mu"].copy()

        if zero_size_velocity:
            means[:, 6] = 0.0
            means[:, 7] = 0.0

        # ---- Step 1: mixing probabilities ----
        # c_j = sum_i pi_ij * mu_i  ;  mix_ij = pi_ij * mu_i / c_j
        c = self.PI.T @ mu                                   # (M,)
        c_safe = np.where(c > 1e-12, c, 1e-12)
        mix = (self.PI * mu[:, None]) / c_safe[None, :]      # (M, M)
        # mix[i, j] = prob of being in mode i given we land in mode j.

        # ---- Step 2: mixed initial conditions per target mode ----
        means_0 = np.einsum("ij,ik->jk", mix, means)         # (M, 8)
        # Cov mixing: cov_0j = sum_i mix_ij*(P_i + (m_i-m_0j)(m_i-m_0j)^T)
        covs_0 = np.zeros_like(covs)
        for j in range(self.NUM_MODES):
            for i in range(self.NUM_MODES):
                d = means[i] - means_0[j]
                covs_0[j] += mix[i, j] * (covs[i] + np.outer(d, d))

        # ---- Step 3: mode-matched prediction ----
        new_means = np.zeros_like(means)
        new_covs = np.zeros_like(covs)
        for j in range(self.NUM_MODES):
            F = self._F[j]
            Q = self._process_noise(means_0[j], j)
            new_means[j] = F @ means_0[j]
            new_covs[j] = F @ covs_0[j] @ F.T + Q

        # Predicted mode prob is c (no measurement yet to update).
        new_mu = c / c.sum()
        new_state = {"means": new_means, "covs": new_covs, "mu": new_mu}

        comb_mean, comb_cov = self._combine(new_means, new_covs, new_mu)
        return new_state, comb_mean, comb_cov

    def imm_update(self, state: dict, measurement: np.ndarray
                   ) -> tuple[dict, np.ndarray, np.ndarray]:
        """Per-mode KF correction + mode-probability update + combine."""
        z = np.asarray(measurement, dtype=np.float64).reshape(4)
        means = state["means"].copy()
        covs = state["covs"].copy()
        mu = state["mu"].copy()

        H = self._H
        new_means = np.zeros_like(means)
        new_covs = np.zeros_like(covs)
        log_lik = np.full(self.NUM_MODES, -np.inf)

        for j in range(self.NUM_MODES):
            mean_j = means[j]
            cov_j = covs[j]
            R = self._measurement_noise(mean_j)
            S = H @ cov_j @ H.T + R
            innov = z - H @ mean_j

            # Cholesky for stable solve and logdet.
            try:
                L, low = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                # Fall back to pseudo-inverse if cov went degenerate.
                S = S + 1e-9 * np.eye(4)
                L, low = scipy.linalg.cho_factor(S, lower=True, check_finite=False)

            # K = P H^T S^-1   (compute via cholesky solve)
            PHt = cov_j @ H.T
            K = scipy.linalg.cho_solve((L, low), PHt.T, check_finite=False).T

            new_mean = mean_j + K @ innov
            new_cov = cov_j - K @ H @ cov_j
            # Symmetrize to fight numerical drift.
            new_cov = 0.5 * (new_cov + new_cov.T)

            new_means[j] = new_mean
            new_covs[j] = new_cov

            # log N(z; H m_j, S)
            sol = scipy.linalg.cho_solve((L, low), innov, check_finite=False)
            quad = float(innov @ sol)
            log_det = 2.0 * np.sum(np.log(np.diag(L)))
            log_lik[j] = -0.5 * (quad + log_det + 4 * np.log(2 * np.pi))

        # Mode posterior:  mu_j' ∝ Lambda_j * mu_j_pred
        # mu_pred is the current mu (which already came out of predict's c).
        log_post = log_lik + np.log(mu + 1e-300)
        log_post -= log_post.max()
        new_mu = np.exp(log_post)
        new_mu /= new_mu.sum()
        # Floor to avoid a mode dying permanently.
        new_mu = np.maximum(new_mu, 1e-3)
        new_mu /= new_mu.sum()

        new_state = {"means": new_means, "covs": new_covs, "mu": new_mu}
        comb_mean, comb_cov = self._combine(new_means, new_covs, new_mu)
        return new_state, comb_mean, comb_cov

    def imm_multi_predict(self, states: list[dict],
                          zero_size_velocity_mask: np.ndarray | None = None
                          ) -> list[tuple[dict, np.ndarray, np.ndarray]]:
        """Run imm_predict on N tracks. Pure-Python loop (small N)."""
        out = []
        for i, st in enumerate(states):
            zsv = bool(zero_size_velocity_mask[i]) if zero_size_velocity_mask is not None else False
            out.append(self.imm_predict(st, zero_size_velocity=zsv))
        return out

    def gmc_apply(self, state: dict, R8x8: np.ndarray, t: np.ndarray
                  ) -> tuple[dict, np.ndarray, np.ndarray]:
        """Apply BoT-SORT's GMC warp to every per-mode mean/cov.

        BoT-SORT's multi_gmc does:
            mean = R8x8 @ mean ;  mean[:2] += t
            cov  = R8x8 @ cov @ R8x8^T
        We replicate that on every mode so the per-mode posterior stays in
        the same global frame as the combined output.
        """
        means = state["means"].copy()
        covs = state["covs"].copy()
        for j in range(self.NUM_MODES):
            means[j] = R8x8 @ means[j]
            means[j, :2] += t
            covs[j] = R8x8 @ covs[j] @ R8x8.T
        new_state = {"means": means, "covs": covs, "mu": state["mu"].copy()}
        comb_mean, comb_cov = self._combine(means, covs, new_state["mu"])
        return new_state, comb_mean, comb_cov

    # -----------------------------------------------------------------
    # Legacy KalmanFilter API surface (CV-only fallback for non-IMM callers)
    # -----------------------------------------------------------------
    def initiate(self, measurement: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
        _, m, c = self.imm_initiate(measurement)
        return m, c

    def predict(self, mean: np.ndarray, covariance: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
        # CV-only KF predict (used by legacy callers that pass in a single
        # combined Gaussian). Identical to BoT-SORT's original.
        F = self._F[0]
        Q = self._process_noise(mean, 0)
        new_mean = F @ mean
        new_cov = F @ covariance @ F.T + Q
        return new_mean, new_cov

    def multi_predict(self, mean: np.ndarray, covariance: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        F = self._F[0]
        new_mean = mean @ F.T
        Qs = np.stack([self._process_noise(m, 0) for m in mean], axis=0)
        left = np.einsum("ij,njk->nik", F, covariance)
        new_cov = np.einsum("nij,kj->nik", left, F) + Qs
        return new_mean, new_cov

    def project(self, mean: np.ndarray, covariance: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
        H = self._H
        R = self._measurement_noise(mean)
        return H @ mean, H @ covariance @ H.T + R

    def update(self, mean: np.ndarray, covariance: np.ndarray,
               measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H = self._H
        z = np.asarray(measurement, dtype=np.float64)
        R = self._measurement_noise(mean)
        S = H @ covariance @ H.T + R
        L, low = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
        K = scipy.linalg.cho_solve((L, low), (covariance @ H.T).T,
                                   check_finite=False).T
        innov = z - H @ mean
        new_mean = mean + K @ innov
        new_cov = covariance - K @ H @ covariance
        new_cov = 0.5 * (new_cov + new_cov.T)
        return new_mean, new_cov

    def gating_distance(self, mean: np.ndarray, covariance: np.ndarray,
                        measurements: np.ndarray, only_position: bool = False,
                        metric: str = "maha") -> np.ndarray:
        """Squared Mahalanobis (or Euclidean) distance from the COMBINED
        predicted measurement distribution.
        """
        proj_mean, proj_cov = self.project(mean, covariance)
        if only_position:
            proj_mean = proj_mean[:2]
            proj_cov = proj_cov[:2, :2]
            measurements = measurements[:, :2]

        d = measurements - proj_mean
        if metric == "gaussian":
            return np.sum(d * d, axis=1)
        elif metric == "maha":
            L = np.linalg.cholesky(proj_cov)
            z = scipy.linalg.solve_triangular(L, d.T, lower=True,
                                              check_finite=False,
                                              overwrite_b=True)
            return np.sum(z * z, axis=0)
        else:
            raise ValueError(f"invalid distance metric: {metric}")
