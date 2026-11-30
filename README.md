# ReCal

Detecting lidar-camera calibration drift from normal driving data.

![Lidar edges vs. camera edges at three calibrations](docs/what_the_score_sees.png)

A self-driving car's lidar and cameras have to agree on where things are. Vibration, potholes, heat, or a repair that wasn't quite right can shift a sensor by a fraction of a degree. That is enough to throw off perception but too small to see, and between scheduled calibrations nobody is checking.

ReCal checks continuously, using data the car already collects. The camera sees edges where brightness changes (white above). The lidar sees edges where distance jumps (red). When the two sensors are aligned, those edges overlap. When one has moved, they drift apart. ReCal scores the overlap, and a drop in that score means something shifted.

## Results

20 frames from KITTI raw drive `2011_09_26_0002`, with simulated shifts from -2° to +2° on each axis.

![Alignment score vs. simulated shift](docs/score_vs_bump.png)

- **Yaw:** a 0.5° shift lowers the score by about 30%, and 15 of 20 frames score highest at the true calibration.
- **Pitch:** downward tilts are caught clearly. Upward tilts up to 2° are not yet distinguishable from the true calibration.
- **Roll:** weak signal so far.

The first version of the score was biased toward busy parts of the image (trees above the road), so shifting points upward looked like an improvement. Subtracting the average score of non-edge lidar points fixed most of that. The remaining pitch and roll asymmetry is what I'm working on next.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tests/test_projection.py && python tests/test_drift.py
python src/project_lidar.py --yaw 1.0    # overlay with a simulated 1° shift
python src/drift_score.py                # score vs. shift plot, written to outputs/
```

Download the `2011_09_26` calibration files and drive `0002` (synced + rectified) from [KITTI raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) and unzip them into `data/2011_09_26/`.

`src/kitti.py` handles loading, projection and simulated shifts. `src/drift.py` contains the alignment score.

## Next

- Explain the pitch and roll asymmetry
- Test on a second drive
- Estimate the size of a shift, not just detect it
- Per-vehicle health over time for a fleet

Based on Levinson and Thrun, *Automatic Online Calibration of Cameras and Lasers* (RSS 2013).
