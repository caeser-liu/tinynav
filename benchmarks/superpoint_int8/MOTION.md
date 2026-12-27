# From SuperPoint detections to relative poses

**Do the faster features still let the camera track a turn?** For every successive pair of left images in the 160-frame test subset, both paths yielded a PnP solution. The INT8 path retained 99.05% of the PnP inliers. Angular agreement with the raw gyroscope was slightly worse overall.

| 159 consecutive steps in the subsample | FP16 | INT8 |
|---|---:|---:|
| PnP returned success | 159 | 159 |
| Temporal matches | 48,187 | 47,911 |
| PnP inliers | 20,168 | 19,977 |
| Median rotation gap to gyro | 0.258° | 0.268° |
| p95 rotation gap to gyro | 1.161° | 1.172° |
| Worst rotation gap to gyro | 2.496° | 2.515° |
| Median absolute turn-magnitude difference | 0.118° | 0.142° |
| Median rotation gap with one direction reversed | 4.252° | 4.269° |
| Median gap on the 86 turns ≥ 2° | 0.301° | 0.314° |

[All 159 rows](motion_results/motion.csv) · [NumPy checks](analyze_motion.py) · [Replay](motion.py)

The two estimates themselves differed by 0.147° at the median and 0.428° at p95. The median and p95 distances between their translation vectors were 8.31 and 37.31 mm. These distances describe disagreement. There is no independent translation reference.

## Inspect the hardest interval

The three largest between-model angular differences cluster in steps 44–46. **Step 45** spans stereo pair indices 2904 to 2912 over 267 ms. It includes the largest measured turn (21.19°). There were 230 and 243 matches, but just 14 and 17 PnP inliers. The two poses differed by 1.47°. Their gaps to the gyro were 0.73° and 1.05°.

As a follow-up, we kept each model's correspondences and depths fixed and varied only the order of the correspondences presented to the same PnP code. Every original order had to reproduce its recorded inlier count and gyro gap before the sweep. We then used NumPy permutation seeds 1–64 and the same OpenCV random seed throughout. All 384 calls returned success.

| Median angular difference from that model's own original order | FP16 | INT8 |
|---|---:|---:|
| Step 44 | 0.218° | 0.819° |
| Step 45 | 1.218° | 0.873° |
| Step 46 | 0.409° | 0.486° |

Point order alone can move the estimate substantially during this turn. This diagnostic cannot separate quantization, geometric conditioning and robust fitting effects. None of the alternatives replaced an original measurement. [All permutations](motion_results/order.csv) · [Order check](order_check.py)

## What the comparison measures

- Reuse the unchanged AGX Orin output tensors from [the primary evaluation](README.md). These images are 8–9 frames apart, with a median interval of 266.86 ms. Adjacent steps share a frame. This is a later analysis of the same recording. No new tuning, fitting or pass criterion was applied.
- On the workstation, pass each pair through TinyNav's FP16 LightGlue with default threshold 0.1. Compute the current frame's depth once with the project's Retinify model and share it across both paths. This separate TensorRT 10.7 reference uses FP32 with TF32 off. The ten layer names specified by the pinned Makefile did not exactly match this ONNX graph. Do not infer mixed-precision depth performance from this diagnostic.
- As in `perception_node.py`, back-project current-frame keypoints using their depth and solve for the current-to-previous transform using the previous keypoints. Both upstream function definitions, decorators included, are extracted from a hash-checked source file to avoid loading ROS message modules. They keep the original (0.1, 10) m range, EPNP, 2 px RANSAC threshold and 0.999 confidence. Clear the caches and check a fresh call each time. No temporal filtering or pose-graph optimization.
- Read both camera calibration messages and all 25,770 raw angular velocity samples from the recording. Interpolate angular velocity at the image header timestamps. For each interval, right-multiply Rodrigues rotations of the trapezoidal increments. Compute the geodesic angle of `R_gyro.T @ R_visual`. Reversing the direction on one side is a control. The absolute difference of the two rotation magnitudes is independent of fixed axis alignment.
- The comparison assumes approximately aligned gyro and infrared optical axes. Gyro bias, timing offsets and residual extrinsic rotation are uncorrected. The bag has zero messages on `/slam/odometry`. Raw gyro integration is a consistency check. Neither successful PnP calls nor this angular comparison establishes trajectory accuracy, robustness on other recordings, or safe navigation.

## Reproduce

From this folder, run `python analyze_motion.py` with NumPy to inspect the published rows. Four synthetic tests in `test_motion_sensors.py` exercise fractional intervals, a linear ramp, noncommuting rotations and invalid ranges.

For the full replay first complete steps 1–4 in [the main instructions](README.md). In that workstation environment use NumPy 1.26.4, OpenCV 4.11.0, Numba 0.61.2 and llvmlite 0.44.0. From the checkout root, retain the original paths and models.

```sh
set -eu
git lfs pull --include="tinynav/models/retinify_0_1_5_dynamic.onnx"
P="$OROOT/motion"
mkdir -p "$P"
export PYTHONPATH="$P:$PWD"
python "$B/test_motion_sensors.py"
python "$B/extract_pose.py" tinynav/core/math_utils.py "$P/replay_pose.py"
python "$B/build_depth.py" "$M/retinify_0_1_5_dynamic.onnx" "$OROOT/plans/retinify.plan"
python "$B/motion.py" "$OROOT/$file" test "$P/motion.csv"
python "$B/motion.py" "$OROOT/$file" test "$P/repeat.csv"
cmp "$P/motion.csv" "$P/repeat.csv"
python "$B/order_check.py" "$OROOT/$file" "$P/motion.csv" "$P/order.csv"
python "$B/analyze_motion.py" "$P/motion.csv" "$P/order.csv"
```

The repeated motion CSVs were byte-identical on the same plans and machine. Rebuilding a TensorRT plan or changing OpenCV may alter individual RANSAC results. The order check selects the three largest disagreements in the supplied CSV and can therefore select different examples on another machine.
