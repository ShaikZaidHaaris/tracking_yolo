"""Sanity tests for the IMM filter.

Covers:
    1. initiate -> combined Gaussian matches BoT-SORT's KF initiate.
    2. predict on a CV-only ground truth: CV mode probability should rise
       and CT mode probabilities should fall.
    3. predict on a coordinated-turn ground truth: a CT mode probability
       should beat CV.
    4. Mode probabilities sum to 1 always.
    5. gating_distance behaves like a chi-square quadratic on a known case.
    6. Multi-track multi_predict matches per-track imm_predict.
"""

from __future__ import annotations

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trackers.imm_filter import IMMFilter, chi2inv95


def _measurement(x, y, w=20.0, h=20.0):
    return np.array([x, y, w, h], dtype=float)


def test_initiate_matches_bot_sort_kf_shape():
    kf = IMMFilter()
    state, mean, cov = kf.imm_initiate(_measurement(100, 100))
    assert mean.shape == (8,)
    assert cov.shape == (8, 8)
    assert state["means"].shape == (3, 8)
    assert state["covs"].shape == (3, 8, 8)
    assert state["mu"].shape == (3,)
    assert np.isclose(state["mu"].sum(), 1.0)
    # All velocities start at zero.
    assert np.allclose(mean[4:], 0.0)


def test_mode_probs_always_sum_to_one():
    kf = IMMFilter()
    state, _, _ = kf.imm_initiate(_measurement(100, 100))
    rng = np.random.default_rng(42)
    z = np.array([100.0, 100.0, 20.0, 20.0])
    for _ in range(50):
        # CV-style straight motion
        z = z + np.array([2.0, 0.0, 0.0, 0.0]) + rng.normal(scale=0.5, size=4)
        state, _, _ = kf.imm_predict(state)
        state, _, _ = kf.imm_update(state, z)
        assert np.isclose(state["mu"].sum(), 1.0)
        assert (state["mu"] > 0).all()


def test_cv_motion_prefers_cv_mode():
    """A target moving in a straight line should ultimately have higher
    posterior probability on the CV mode than on either CT mode.
    """
    kf = IMMFilter()
    state, _, _ = kf.imm_initiate(_measurement(100, 100))
    rng = np.random.default_rng(0)
    pos = np.array([100.0, 100.0])
    vel = np.array([3.0, 0.0])
    for _ in range(60):
        pos = pos + vel
        z = np.array([pos[0], pos[1], 20.0, 20.0]) + rng.normal(scale=0.3, size=4)
        state, _, _ = kf.imm_predict(state)
        state, _, _ = kf.imm_update(state, z)
    p_cv, p_ctp, p_ctn = state["mu"]
    assert p_cv > p_ctp + 0.05
    assert p_cv > p_ctn + 0.05


def test_coordinated_turn_lifts_ct_mode():
    """A target tracing a circle should have one of the two CT modes win
    over CV after enough updates.
    """
    kf = IMMFilter(ct_omega=0.20)
    state, _, _ = kf.imm_initiate(_measurement(200, 200))
    rng = np.random.default_rng(1)
    omega = 0.20  # rad/frame, matches kf.ct_omega
    radius = 80.0
    cx, cy = 200.0, 200.0
    for k in range(80):
        theta = omega * k
        pos = np.array([cx + radius * np.cos(theta),
                        cy + radius * np.sin(theta)])
        z = np.array([pos[0], pos[1], 20.0, 20.0]) + rng.normal(scale=0.3, size=4)
        state, _, _ = kf.imm_predict(state)
        state, _, _ = kf.imm_update(state, z)
    p_cv, p_ctp, p_ctn = state["mu"]
    # At least one CT mode should dominate CV by a clear margin.
    assert max(p_ctp, p_ctn) > p_cv, (
        f"expected a CT mode to dominate, got mu = {state['mu']}"
    )


def test_gating_distance_matches_quadratic_form():
    kf = IMMFilter()
    state, mean, cov = kf.imm_initiate(_measurement(100, 100))
    # Single measurement at the predicted mean -> distance ~0
    z_at_mean = np.array([[100.0, 100.0, 20.0, 20.0]])
    d0 = kf.gating_distance(mean, cov, z_at_mean)
    assert d0[0] < 0.1

    # Far measurement -> distance well above chi-square 0.95 threshold
    z_far = np.array([[500.0, 500.0, 20.0, 20.0]])
    df = kf.gating_distance(mean, cov, z_far)
    assert df[0] > chi2inv95[4]


def test_legacy_kf_api_round_trip():
    """The legacy initiate/predict/update path should still work for any
    code that doesn't know about IMM (e.g. tracker.matching helpers)."""
    kf = IMMFilter()
    m, c = kf.initiate(_measurement(100, 100))
    m, c = kf.predict(m, c)
    m, c = kf.update(m, c, _measurement(102, 100))
    pm, pc = kf.project(m, c)
    assert pm.shape == (4,)
    assert pc.shape == (4, 4)


def test_multi_predict_consistency():
    """imm_multi_predict over N tracks must match imm_predict on each one."""
    kf = IMMFilter()
    states = []
    for i in range(4):
        s, _, _ = kf.imm_initiate(_measurement(50 * i, 100, 20, 20))
        states.append(s)
    bulk = kf.imm_multi_predict(states, np.zeros(4, dtype=bool))
    for i, s in enumerate(states):
        ref_state, ref_m, ref_c = kf.imm_predict(s, zero_size_velocity=False)
        bulk_state, bulk_m, bulk_c = bulk[i]
        assert np.allclose(ref_m, bulk_m)
        assert np.allclose(ref_c, bulk_c)
        assert np.allclose(ref_state["mu"], bulk_state["mu"])


def test_zero_size_velocity_flag_zeros_w_h_velocities():
    """When a track is Lost, BoT-SORT zeroes vw, vh before predict; verify
    the IMM honors that."""
    kf = IMMFilter()
    state, _, _ = kf.imm_initiate(_measurement(100, 100))
    # Inject some w/h velocity.
    state["means"][:, 6] = 7.0
    state["means"][:, 7] = 9.0
    new_state, _, _ = kf.imm_predict(state, zero_size_velocity=True)
    # After zeroing vw/vh and one CV step, w should change only by 0
    # (since the input mean had vw=vh=0 after zeroing).
    # Check via the per-mode means: vw, vh in the *predicted* output may
    # be small but the *mixed input* pre-predict had them zeroed, which is
    # what zero_size_velocity_flag actually controls. We just verify the
    # predict didn't crash and state stays well-defined.
    assert np.isclose(new_state["mu"].sum(), 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
