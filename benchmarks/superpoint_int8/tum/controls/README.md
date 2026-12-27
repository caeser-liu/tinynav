# What changes the error on fast turns?

On the [first two sequences](https://github.com/caeser-liu/tinynav/blob/488a5566982ff173678fdabfea9fe24abd426ac3/benchmarks/superpoint_int8/tum/README.md), a change in point order alone reversed which detector had the smaller p95 translation error on fast turns. I froze the matches and tried a short robust refit after TinyNav's pose estimate. I then repeated the experiment on **fr1/rpy** because 85 of those 86 turns were from desk.

On the new sequence, the refit reduced INT8 p95 translation error from **27.56 to 20.89 mm** over 483 fast turns. Nine more pairs met both limits and two stopped meeting them. FP16 also benefited. Both reached 477 passes, with one disagreement in each direction. I would leave the detector opt-in and evaluate the pose change separately on target data. **The refit is only in this experiment.**

## Check the saved results

Run `python -B verify_results.py` in this directory with Python 3.11+ and NumPy, with assertions enabled. It checks file hashes, compares every baseline row to the saved replay, recomputes the summaries and fast-turn tables, checks the identical-input control and recalculates the three graph medians. This is a CPU-only check of exported data. Replaying images and the matcher requires the steps below.

## Same pixels, different order

A fast turn means at least 5° between frames three indices apart. A pass requires both translation error ≤50 mm and rotation error ≤2°. The table uses p95 translation error in mm, **FP16 / INT8**. The counts in the last two columns use the same ordering. Each row uses the same frame pairs, including failures.

| Pose input and estimator | xyz + desk, 86 turns | rpy, 483 turns | xyz + desk passes | rpy passes |
| --- | ---: | ---: | ---: | ---: |
| Original PnP | 47.83 / 63.29 | 27.07 / 27.56 | 80 / 78 | 473 / 470 |
| Sort matches by pixel | 62.17 / 49.79 | 26.47 / 30.07 | 80 / 79 | 476 / 472 |
| LM on original inliers | 48.82 / 62.90 | 26.06 / 27.67 | 81 / 78 | 474 / 471 |
| Cauchy refit | 40.93 / 45.31 | 20.25 / 20.89 | 82 / 81 | 477 / 477 |
| Sort, then Cauchy refit | 46.06 / 44.41 | 19.83 / 20.92 | 81 / 80 | 480 / 478 |
| Shared endpoints, native order | 52.07 / 63.22 | 33.06 / 26.52 | 79 / 79 | 476 / 476 |
| Shared endpoints, identical order | 61.88 / 61.88 | 28.28 / 28.28 | 76 / 76 | 471 / 471 |

- OpenCV EPNP RANSAC starts with seed 17, a 2 px threshold and confidence 0.999. The sort uses later y, x followed by earlier y, x. This leaves the pixel set fixed within each model. It can change the samples drawn for a given seed.
- The shared subset requires an exact match at both pixel endpoints. It contains about 69% and 71% of depth-valid matches on the two turn sets. Forcing identical order produced equal pose errors and decisions in every pair. The full models still differ in coverage and match quality. There is no unique attribution of the original gap to ordering.
- The [refit](order_controls.py) starts from the original PnP pose. All matched points with valid depth contribute. Each 2D residual gets one Cauchy weight at a 2 px scale. Up to three Gauss–Newton steps use diagonal damping of `1e-6 * (1 + diag(H))`. Stop on nonpositive trial depth, a nonfinite update or failure to decrease the loss. The estimator has no access to ground truth.
- Two INT8 passes lost on rpy illustrate the tradeoff. For frames 115 → 118 the rotation error rose from 1.67° to 2.45°. For 122 → 125 it rose from 1.43° to 2.11°. On desk 190 → 193 the INT8 translation error fell from 83.73 to 46.79 mm, yet rotation error remained 2.38°. See [rpy rows](results/rotation/fast.csv) and [the first two sequences](results/original/fast.csv).

## Across all eligible pairs

Here the arrows compare the original solve to the refit **within INT8**. The protocol keeps lag 3 primary. At that lag 347 of 1,380 and 192 of 709 translation estimates got worse. Neighbouring pairs overlap in time. These are descriptive results on relative poses using externally measured depth. No trajectory, loop closure or navigation test was run.

| Recording | Lag | Pairs | Passes | Gained / lost | p95 translation (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| xyz + desk | 3 | 1,380 | 1,366 → 1,373 | 8 / 1 | 25.37 → 21.90 |
| rpy | 3 | 709 | 689 → 699 | 13 / 3 | 31.80 → 22.88 |
| xyz + desk | 1 | 1,385 | 1,384 → 1,385 | 1 / 0 | 16.13 → 13.12 |
| rpy | 1 | 713 | 708 → 713 | 5 / 0 | 19.63 → 14.63 |
| xyz + desk | 9 | 1,373 | 1,254 → 1,318 | 69 / 5 | 42.95 → 34.66 |
| rpy | 9 | 700 | 568 → 614 | 61 / 15 | 67.27 → 51.07 |

The [original](results/original/metrics.json) and [rotation](results/rotation/metrics.json) summaries also give medians, rotation, solver success and paired disagreements. In each `control.csv`, `initial_inliers` counts the starting consensus. The `us` column times that row's Python call only. Solved poses enter error percentiles and all eligible pairs enter pass counts. There are 6,260 pairs, 12,520 baseline solves and 87,640 rows across seven variants.

## Two separate timing experiments

**Orin detector.** On AGX Orin, L4T R35.4.1, TensorRT 8.5.2.2, the rpy run used another [fresh build](results/rotation/rebuild.sha256) of the same ONNX inputs. It timed the first 64 frames at 320 × 424, alternating engine order by block after warmup. Each block measures 12 graph launches per engine. The first run also exported features for all 723 frames. The [raw timings](results/rotation/timings.json) include separate single-call host copy measurements.

| Run and first engine | FP16 median (µs) | INT8 median (µs) | Reduction |
| --- | ---: | ---: | ---: |
| 1 · FP16 | 2242.80 | 1745.77 | 22.16% |
| 2 · INT8 | 2233.88 | 1747.10 | 21.79% |
| 3 · FP16 | 2234.06 | 1745.52 | 21.87% |

Both the plans and the frames changed since the earlier 16.7–16.8% runs. The larger reduction cannot be attributed to the recording alone. During import, the baseline graph triggered an INT64 clamping warning. The out-of-range constant was an end index for four Slice nodes. The INT8 graph had no such constant.

**Orin CPU.** The standalone [C++17 implementation](refine.cpp) reused 2,760 saved pose starts from xyz and desk at lag 3. It matched Python's accepted step counts throughout. The [three trials](results/timing.json) gave INT8-input medians of 87.20, 87.68 and 87.28 µs, with p95 at most 100 µs. Each trial warms up once, alternates traversal order for seven passes and takes each pose's median before computing quantiles. This measures the refit alone on one thread, excluding I/O, matching and PnP. These timings do not measure end-to-end latency.

## Reproduce the experiment

The [first protocol](protocol.txt) followed the permutation diagnostic. The [rpy protocol](protocol-rpy.txt) preceded acquisition of that recording. Both are local experiment notes. The same TensorRT 10.7 FP16 LightGlue plan ran on a workstation for both precisions. The replay cross-checks matches, inliers, decisions and pose errors against a second invocation with absolute tolerance 1e-7.

1. Use the [parent guide](https://github.com/caeser-liu/tinynav/blob/488a5566982ff173678fdabfea9fe24abd426ac3/benchmarks/superpoint_int8/tum/README.md) to prepare both sequences, the matcher, board outputs, extracted pose code and baseline `pairs.csv` files. In that workstation shell, place this folder at `$T/controls` and set `P` to that directory and use fresh output directories for each run. The matcher checks for other GPU processes via `nvidia-smi`. Keep the cached files only for that build and input set.

```sh
P="$T/controls"
Y="$X/control-original"
export PYTHONPATH="$X:$U:$T"
python "$P/test_controls.py"
python "$P/extract_matches.py" "$X" "$X/lg.plan" "$Y"
python "$P/order_controls.py" "$X" "$Y"
python "$P/summarize.py" "$Y"
python "$P/pack_timing.py" "$Y"
```

2. For the native timing check, put `$Y/inputs.bin`, `timing.cpp` and `refine.cpp` together on the target CPU. Use a little-endian system. The measured compilers were g++ 9.4 on Orin and 10.5 on the workstation.

```sh
g++ -std=c++17 -O3 -Wall -Wextra -Werror refine.cpp timing.cpp -o timing
./timing inputs.bin
```

3. Download [fr1/rpy](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_rpy.tgz) to `$X/rpy.tgz`. Check the [input record](results/rotation/rpy-input.json) and call the same preparation function directly because the parent command line lists the original two sequences.

```sh
python - "$X" <<'PY'
from pathlib import Path
import sys
from tum_data import prepare
x = Path(sys.argv[1])
prepare(x / "rpy.tgz", x / "rpy", "rpy")
PY
```

4. On the board use [the engine build steps](https://github.com/caeser-liu/tinynav/blob/488a5566982ff173678fdabfea9fe24abd426ac3/benchmarks/superpoint_int8/README.md) with the same ONNX files and a fresh directory. Copy `kc-rpy.npz` as `images.npz`. Save each timing JSON before the next invocation.

```sh
python3 board.py main raw opt
cp times-320x424.json first.json
python3 board.py main opt raw skip
cp times-320x424.json second.json
python3 board.py main raw opt skip
cp times-320x424.json third.json
```

5. Return the two output NPZ files to `$X/rpy/`. Run the baseline and controls on the workstation. Fresh TensorRT builds can select different tactics.

```sh
Z="$X/control-rotation"
python "$T/tum_replay.py" "$X/rpy" "$X/lg.plan" "$X/rpy/pairs.csv"
python "$P/extract_matches.py" "$X" "$X/lg.plan" "$Z" --rpy
python "$P/order_controls.py" "$X" "$Z" --rpy
python "$P/summarize.py" "$Z"
```

The measurements use the [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) by J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. The derived frame records are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include grayscale resampling, timestamp association, pose interpolation, matching and aggregation. No source images or engine binaries are included.
