"""Overlay KITTI lidar points on a camera image.

Examples (run from the repo root):
    python src/project_lidar.py
    python src/project_lidar.py --frame 10
    python src/project_lidar.py --yaw 1.0          # preview a 1 degree "bump"

Output: outputs/overlay_<frame>[_bumped].png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kitti import bump_extrinsics, load_calib, load_velodyne, project_to_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2011_09_26", help="KITTI date folder in data/")
    ap.add_argument("--drive", default="0002", help="drive number, e.g. 0002")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--roll", type=float, default=0.0, help="bump, degrees")
    ap.add_argument("--pitch", type=float, default=0.0, help="bump, degrees")
    ap.add_argument("--yaw", type=float, default=0.0, help="bump, degrees")
    args = ap.parse_args()

    date_dir = ROOT / "data" / args.date
    drive_dir = date_dir / f"{args.date}_drive_{args.drive}_sync"
    name = f"{args.frame:010d}"
    img_path = drive_dir / "image_02" / "data" / f"{name}.png"
    velo_path = drive_dir / "velodyne_points" / "data" / f"{name}.bin"

    for p in (date_dir / "calib_cam_to_cam.txt", date_dir / "calib_velo_to_cam.txt", img_path, velo_path):
        if not p.exists():
            raise SystemExit(f"Missing: {p}\nSee README.md > Get the data.")

    calib = load_calib(date_dir)
    bumped = any([args.roll, args.pitch, args.yaw])
    if bumped:
        calib = bump_extrinsics(calib, args.roll, args.pitch, args.yaw)

    image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    uv, depth = project_to_image(load_velodyne(velo_path), calib, image.shape)

    h, w = image.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image)
    ax.scatter(uv[:, 0], uv[:, 1], c=depth, cmap="turbo", s=1.5, vmin=0, vmax=50)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")

    suffix = f"_bumped_r{args.roll}_p{args.pitch}_y{args.yaw}" if bumped else ""
    out = ROOT / "outputs" / f"overlay_{name}{suffix}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"{len(uv)} points projected -> {out}")


if __name__ == "__main__":
    main()
