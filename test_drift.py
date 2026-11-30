"""Synthetic checks for the drift score (no KITTI needed).

Run: python tests/test_drift.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from drift import alignment_score, lidar_edge_weights  # noqa: E402
from kitti import KittiCalib, bump_extrinsics  # noqa: E402

# Same made-up camera as test_projection: lidar and camera share an origin.
VELO_TO_CAM = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
F, CX, CY = 700.0, 600.0, 180.0
P = np.array([[F, 0, CX, 0], [0, F, CY, 0], [0, 0, 1, 0]], float)
CALIB = KittiCalib(VELO_TO_CAM, np.eye(4), P)
H, W = 375, 1242


def test_edge_weights_mark_near_side_of_a_jump():
    # One scan ring: wall at 10 m, a pole at 5 m (2 points), wall again.
    pts = np.array([[10, 2, 0], [10, 1, 0], [5, 0.2, 0], [5, 0.1, 0], [10, -1, 0]], float)
    w = lidar_edge_weights(pts)
    assert w[2] > 0 and w[3] > 0          # pole edges (near side) are marked
    assert w[0] == 0 and w[1] == 0        # far wall is not


def _scene():
    """An image whose only edge is a vertical line at column CX, plus a lidar scan
    with edge points straight ahead (which project onto that line) and
    background points off to the side."""
    edge_map = np.zeros((H, W), np.float32)
    edge_map[:, int(CX)] = 1.0
    zs = np.linspace(-1, 1, 20)
    edge_pts = np.c_[np.full(20, 10.0), np.zeros(20), zs]           # x=10 m ahead, y=0 -> column CX
    bg_pts = np.c_[np.full(40, 10.0), np.linspace(2, 4, 40), np.zeros(40)]
    pts = np.vstack([edge_pts, bg_pts])
    weights = np.r_[np.ones(20), np.zeros(40)]
    return pts, weights, edge_map


def test_score_is_highest_at_true_calibration():
    pts, weights, emap = _scene()
    true = alignment_score(pts, weights, emap, CALIB)
    for b in (-1.0, -0.25, 0.25, 1.0):
        assert alignment_score(pts, weights, emap, bump_extrinsics(CALIB, yaw_deg=b)) < true


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
