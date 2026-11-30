"""Edge-alignment score: do lidar depth edges land on image edges?

Idea (after Levinson & Thrun, "Automatic Online Calibration of Cameras and
Lasers", RSS 2013): where the lidar sees a sudden jump in range (the edge of a
car, pole or wall), the camera usually sees an intensity edge too. With correct
calibration those two kinds of edges overlap; a bumped sensor pulls them apart.

    score = (weighted mean of E at lidar EDGE points)
          - (plain mean of E at all other lidar points)

    w_i : how strong lidar point i's depth edge is (bigger jump = bigger weight)
    E   : image "edge closeness" map, 1 on an image edge, fading to 0 a few
          pixels away (so near-misses still count a little)

Why subtract the second term: some parts of an image are just busier (trees
above the road are full of edges), so sliding ALL the dots there raises the
first term even when alignment got worse. The second term measures that
background busyness, so the difference rewards edge-on-edge alignment only.

Higher score = better alignment. A correctly calibrated car should sit at the
peak; bumps in any direction should lower it.
"""

from __future__ import annotations

import cv2
import numpy as np

from kitti import KittiCalib, project_to_image


def lidar_edge_weights(points_velo: np.ndarray, min_jump_m: float = 0.3) -> np.ndarray:
    """Per-point depth-edge strength.

    KITTI's Velodyne points come ordered along each laser ring, so a point's
    neighbours in the array are its neighbours in the scan. A point is an edge
    when it is much CLOSER than a neighbour (the near side of an object border).

    Returns an N array: 0 for non-edge points, sqrt(jump in meters) otherwise.
    """
    r = np.linalg.norm(points_velo, axis=1)                 # range from the lidar, meters
    prev_jump = np.r_[0.0, r[:-1] - r[1:]]                  # neighbour farther than me -> positive
    next_jump = np.r_[r[1:] - r[:-1], 0.0]
    jump = np.maximum(np.maximum(prev_jump, next_jump), 0.0)
    jump[jump < min_jump_m] = 0.0
    jump[jump > 20.0] = 0.0                                 # ring wrap-arounds, not real edges
    return np.sqrt(jump)


def image_edge_map(image_rgb: np.ndarray, falloff_px: float = 2.0) -> np.ndarray:
    """Edge-closeness map E in [0, 1], same size as the image.

    Canny finds intensity edges; a distance transform gives every pixel its
    distance (px) to the nearest edge; E = exp(-distance / falloff_px).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 100, 200)                      # tuned on drive 0002, 20 frames
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)  # 0 on edges
    return np.exp(-dist / falloff_px).astype(np.float32)


def alignment_score(
    points_velo: np.ndarray,
    weights: np.ndarray,
    edge_map: np.ndarray,
    calib: KittiCalib,
) -> float:
    """Edge-point closeness minus background closeness under `calib` (higher = better)."""

    def closeness(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv, _, idx = project_to_image(points_velo[mask], calib, edge_map.shape, return_index=True)
        px = uv.astype(int)                                 # (u, v) -> column, row
        return edge_map[px[:, 1], px[:, 0]], idx

    is_edge = weights > 0
    e_edge, idx = closeness(is_edge)
    e_bg, _ = closeness(~is_edge)
    if len(e_edge) == 0 or len(e_bg) == 0:
        return 0.0
    w = weights[is_edge][idx]
    return float(np.sum(w * e_edge) / np.sum(w) - np.mean(e_bg))
