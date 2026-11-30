"""Sanity checks for the projection math using a made-up camera (no KITTI needed).

Run: python -m pytest tests   (or: python tests/test_projection.py)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kitti import KittiCalib, bump_extrinsics, project_to_image  # noqa: E402

# Lidar (x forward, y left, z up) -> camera (x right, y down, z forward), same origin.
VELO_TO_CAM = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
F, CX, CY = 700.0, 600.0, 180.0
P = np.array([[F, 0, CX, 0], [0, F, CY, 0], [0, 0, 1, 0]], float)
CALIB = KittiCalib(VELO_TO_CAM, np.eye(4), P)
SHAPE = (375, 1242)


def test_point_straight_ahead_hits_center():
    uv, depth = project_to_image(np.array([[10.0, 0, 0]]), CALIB, SHAPE)
    assert np.allclose(uv[0], [CX, CY]) and np.isclose(depth[0], 10.0)


def test_point_to_the_left_lands_left():
    uv, _ = project_to_image(np.array([[10.0, 1.0, 0]]), CALIB, SHAPE)
    assert uv[0, 0] < CX


def test_points_behind_are_dropped():
    uv, _ = project_to_image(np.array([[-10.0, 0, 0]]), CALIB, SHAPE)
    assert len(uv) == 0


def test_one_degree_yaw_moves_pixels_about_f_tan_1deg():
    bumped = bump_extrinsics(CALIB, yaw_deg=1.0)
    uv0, _ = project_to_image(np.array([[20.0, 0, 0]]), CALIB, SHAPE)
    uv1, _ = project_to_image(np.array([[20.0, 0, 0]]), bumped, SHAPE)
    shift = abs(uv1[0, 0] - uv0[0, 0])
    assert np.isclose(shift, F * np.tan(np.radians(1.0)), rtol=0.01)  # ~12 px


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
