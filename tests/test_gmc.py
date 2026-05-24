"""GMC edge cases (sparse optical flow on feature-poor frames)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cv2 = pytest.importorskip("cv2")

from trackers.gmc import GMC


def test_sparse_opt_flow_survives_no_corners():
    """DVS / flat frames may yield zero goodFeaturesToTrack points."""
    gmc = GMC(method="sparseOptFlow", downscale=1)
    flat = np.zeros((720, 1280, 3), dtype=np.uint8)
    # frame 1: cold start
    H1 = gmc.apply(flat)
    assert H1.shape == (2, 3)
    # frame 2: prevKeyPoints is None — must not call LK with empty input
    H2 = gmc.apply(flat)
    assert H2.shape == (2, 3)
    np.testing.assert_allclose(H2, np.eye(2, 3), atol=1e-6)
