"""KITTI raw loading, lidar-to-camera projection, and calibration "bumps".

Coordinate frames (KITTI raw):
    velo  : Velodyne lidar.  x forward, y left, z up.
    cam0  : unrectified reference camera. x right, y down, z forward.
    rect  : rectified camera frame shared by all cameras.
    image : pixel coordinates (u right, v down) of camera 2 (left color).

Chain for a lidar point X_velo (homogeneous 4x1):
    X_cam0 = Tr_velo_to_cam @ X_velo      (rigid: rotation + translation)
    X_rect = R_rect_00 @ X_cam0           (rectifying rotation)
    x_img  = P_rect_02 @ X_rect           (3x4 projection, then divide by depth)

Calibration drift = a small error in Tr_velo_to_cam. `bump_extrinsics`
simulates that error so we can test whether a detector notices it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class KittiCalib:
    Tr_velo_to_cam: np.ndarray  # 4x4 lidar -> camera 0
    R_rect_00: np.ndarray       # 4x4 (3x3 rotation padded) camera 0 -> rectified
    P_rect_02: np.ndarray       # 3x4 rectified -> camera 2 pixels


def _read_calib_file(path: Path) -> dict[str, np.ndarray]:
    """Parse a KITTI calib txt file into {key: float array}."""
    values: dict[str, np.ndarray] = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        try:
            values[key.strip()] = np.array([float(x) for x in raw.split()])
        except ValueError:
            pass  # skips non-numeric lines like calib_time
    return values


def load_calib(date_dir: str | Path) -> KittiCalib:
    """Load calibration from a KITTI date folder, e.g. data/2011_09_26."""
    date_dir = Path(date_dir)
    cam = _read_calib_file(date_dir / "calib_cam_to_cam.txt")
    velo = _read_calib_file(date_dir / "calib_velo_to_cam.txt")

    Tr = np.eye(4)
    Tr[:3, :3] = velo["R"].reshape(3, 3)
    Tr[:3, 3] = velo["T"]

    R_rect = np.eye(4)
    R_rect[:3, :3] = cam["R_rect_00"].reshape(3, 3)

    P_rect_02 = cam["P_rect_02"].reshape(3, 4)
    return KittiCalib(Tr_velo_to_cam=Tr, R_rect_00=R_rect, P_rect_02=P_rect_02)


def load_velodyne(bin_path: str | Path) -> np.ndarray:
    """Load an Nx3 array of lidar points (x, y, z) in the velo frame.

    KITTI .bin files store float32 (x, y, z, reflectance); we drop reflectance.
    """
    pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)
    return pts[:, :3].astype(np.float64)


def project_to_image(
    points_velo: np.ndarray,
    calib: KittiCalib,
    image_shape: tuple[int, int],
    return_index: bool = False,
):
    """Project lidar points into camera 2.

    Returns:
        uv    : Mx2 pixel coordinates of points that land inside the image.
        depth : M depths (meters along the camera's forward axis) for those points.
        index : (only if return_index) M indices into `points_velo` of the kept points,
                so per-point data (e.g. edge weights) can follow them.
    """
    h, w = image_shape[:2]
    n = points_velo.shape[0]
    X_velo = np.hstack([points_velo, np.ones((n, 1))]).T        # 4xN

    X_rect = calib.R_rect_00 @ calib.Tr_velo_to_cam @ X_velo    # 4xN, camera frame
    depth = X_rect[2]

    in_front = depth > 0.5                                       # drop points behind/at camera
    x_img = calib.P_rect_02 @ X_rect[:, in_front]               # 3xM
    uv = (x_img[:2] / x_img[2]).T                                # divide by depth -> pixels
    depth = depth[in_front]

    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if return_index:
        index = np.flatnonzero(in_front)[inside]
        return uv[inside], depth[inside], index
    return uv[inside], depth[inside]


def rotation_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """3x3 rotation from roll/pitch/yaw in DEGREES (applied about x, y, z)."""
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def bump_extrinsics(
    calib: KittiCalib,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> KittiCalib:
    """Return a copy of `calib` with the lidar->camera transform nudged.

    The error is applied in the lidar frame, like a physically shifted lidar:
        Tr_bumped = Tr_true @ delta
    """
    delta = np.eye(4)
    delta[:3, :3] = rotation_matrix(roll_deg, pitch_deg, yaw_deg)
    delta[:3, 3] = shift_m
    return KittiCalib(
        Tr_velo_to_cam=calib.Tr_velo_to_cam @ delta,
        R_rect_00=calib.R_rect_00.copy(),
        P_rect_02=calib.P_rect_02.copy(),
    )
