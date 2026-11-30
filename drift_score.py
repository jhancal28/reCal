"""Does the alignment score drop when the sensor is bumped?

For each frame, compute the edge-alignment score at the true calibration and at
simulated bumps (yaw, pitch, roll) of -2..+2 degrees. Scores are divided by the
frame's score at 0 degrees, so 1.0 = as good as the true calibration.

Run from the repo root:
    python src/drift_score.py --drive 0002
    python src/drift_score.py --drive 0002 --frames 0 4 8

Outputs:
    outputs/score_vs_bump.png   relative score vs. bump size, one line per axis
    outputs/score_vs_bump.csv   the raw numbers behind the plot
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from drift import alignment_score, image_edge_map, lidar_edge_weights  # noqa: E402
from kitti import bump_extrinsics, load_calib, load_velodyne  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BUMPS_DEG = [-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2]
AXES = ["yaw", "pitch", "roll"]


def available_frames(drive_dir: Path) -> list[int]:
    """Frames that have both a camera image and a lidar scan."""
    imgs = {p.stem for p in (drive_dir / "image_02" / "data").glob("*.png")}
    bins = {p.stem for p in (drive_dir / "velodyne_points" / "data").glob("*.bin")}
    return sorted(int(s) for s in imgs & bins)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2011_09_26")
    ap.add_argument("--drive", default="0002")
    ap.add_argument("--frames", type=int, nargs="*", help="default: 20 frames spread across the drive")
    args = ap.parse_args()

    date_dir = ROOT / "data" / args.date
    drive_dir = date_dir / f"{args.date}_drive_{args.drive}_sync"
    calib = load_calib(date_dir)

    frames = args.frames or available_frames(drive_dir)
    if not args.frames and len(frames) > 20:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 20).astype(int)]
    if not frames:
        raise SystemExit(f"No frames found in {drive_dir}")

    # rel[axis][bump] = list of per-frame relative scores
    rel = {a: {b: [] for b in BUMPS_DEG} for a in AXES}
    rows = []
    for f in frames:
        name = f"{f:010d}"
        image = cv2.cvtColor(cv2.imread(str(drive_dir / "image_02" / "data" / f"{name}.png")), cv2.COLOR_BGR2RGB)
        pts = load_velodyne(drive_dir / "velodyne_points" / "data" / f"{name}.bin")
        weights = lidar_edge_weights(pts)
        emap = image_edge_map(image)

        base = alignment_score(pts, weights, emap, calib)
        for axis in AXES:
            for b in BUMPS_DEG:
                bumped = bump_extrinsics(calib, **{f"{axis}_deg": b})
                s = alignment_score(pts, weights, emap, bumped)
                rel[axis][b].append(s / base)
                rows.append({"frame": f, "axis": axis, "bump_deg": b, "score": s, "relative": s / base})
        print(f"frame {f}: base score {base:.3f}")

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "score_vs_bump.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for axis, color in zip(AXES, ["#2a6fdb", "#e07a1f", "#2e9e5b"]):
        mean = np.array([np.mean(rel[axis][b]) for b in BUMPS_DEG])
        std = np.array([np.std(rel[axis][b]) for b in BUMPS_DEG])
        ax.plot(BUMPS_DEG, mean, marker="o", color=color, label=axis)
        ax.fill_between(BUMPS_DEG, mean - std, mean + std, color=color, alpha=0.12)
    ax.axvline(0, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("Simulated bump (degrees)")
    ax.set_ylabel("Alignment score (1.0 = true calibration)")
    ax.set_title(f"Alignment score vs. simulated bump ({len(frames)} frames, drive {args.drive})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "score_vs_bump.png")

    for axis in AXES:
        print(f"{axis:>5}: 1 deg bump -> {np.mean(rel[axis][1]):.3f}, 2 deg -> {np.mean(rel[axis][2]):.3f} (1.000 = true)")
    print(f"Saved {out_dir / 'score_vs_bump.png'} and score_vs_bump.csv")


if __name__ == "__main__":
    main()
