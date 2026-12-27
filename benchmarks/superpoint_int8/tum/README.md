# Can the faster detector track motion on unseen RGB-D recordings?

The mixed-precision SuperPoint engine cut median CUDA graph time by **16.7% on xyz and 16.8% on desk** on AGX Orin. Both feature sets recovered all 1,380 primary relative poses. In the 86 fastest turns, translation error at p95 rose from **47.8 to 63.3 mm**. I would keep FP16 as the default and test the optional INT8 path on turns from the target robot.

## Audit in one command

From the repository root with Python 3.11+ and NumPy, run `python -B benchmarks/superpoint_int8/tum/verify.py`. It checks the saved inputs to the analysis, reconstructs [the summary](results/summary.json), reruns the statistics on point permutations in a temporary directory, and prints the three largest translation losses. No models, downloads or GPU are needed for this step. Keep assertions enabled.

| Three frames apart, about 100 ms | FP16 | INT8 |
| --- | ---: | ---: |
| Solved | 1,380 | 1,380 |
| Within both 50 mm and 2° | 1,369 | 1,366 |
| Translation error, median / p95 (mm) | 7.33 / 24.91 | 7.63 / 25.37 |
| Rotation error, median / p95 (°) | 0.420 / 1.356 | 0.429 / 1.372 |
| Matches within 3 px using reference motion, valid depth only | 67.23% | 67.15% |
| PnP inliers | 242,206 | 241,826 |
| Within both limits on turns of at least 5° | 80 / 86 | 78 / 86 |

Eight pairs fell outside the two limits and five moved inside. At one frame the counts were 1,383 vs 1,384 of 1,385. At nine frames they were 1,258 vs 1,254 of 1,373. These are descriptive thresholds recorded in the local [protocol](protocol.json) before scoring. They have no external registration or upstream acceptance status. Adjacent pairs overlap in time.

### Where it breaks

[Desk](results/desk/pairs.csv), frames 190 → 193, has the largest translation increase at the primary lag, from 42.19 to 83.73 mm. PnP used 24 and 21 inliers. Reordering each set of correspondences 128 ways while keeping the PnP seed fixed put the estimates within both limits in 33 and 59 trials respectively. The decision for this pair depends on the input order.

For all 86 rapid turns (85 from desk), take each pair’s median translation error across 128 orders and then the p95 across pairs. The result is 46.75 vs 48.18 mm. The pass decision changed with order for 29 FP16 and 27 INT8 pairs. This diagnostic leaves the original 47.83 vs 63.29 mm result in place. The two models can produce different correspondences, so the experiment cannot separate every quantization effect from sampling effects. See [per-pair results](results/desk/turn_summary.csv) and the [xyz counterpart](results/xyz/turn_summary.csv).

[Follow-up on point order and fr1/rpy](controls/README.md) repeats the comparison on 483 more fast turns. It includes a separate three-step pose refit, the two INT8 pass regressions in that subset and a standalone Orin CPU timing check. The original results below remain unchanged.

## What was held fixed

- Neither sequence was used for calibration or refinement. The comparison uses external registered depth for the later frame. It measures relative pose pair by pair. Full trajectories, loop closure, onboard depth estimation and closed-loop navigation remain untested.
- There were 1,411 RGB frames and 1,405 primary candidate pairs. Eleven lacked eligible reference poses and fourteen exceeded the depth timing tolerance. Frame eligibility depends only on timestamps. For all three lags, see [xyz inputs](results/xyz/input.json) and [desk inputs](results/desk/input.json).
- We interpolated position linearly and rotation by SLERP across brackets up to 25 ms. We used the nearest depth within 20 ms, choosing the earlier sample on ties. We used the registered camera intrinsics in the protocol and divided depth by 5,000 to get metres. No scale or trajectory alignment was fit.
- SuperPoint ran on AGX Orin with L4T R35.4.1 and TensorRT 8.5.2.2. The two engines were rebuilt once using the [same ONNX inputs](results/rebuild.sha256). The fresh plans were reused for three sets of 64 paired timing blocks, each with 12 graph launches per engine. Timing covers the detector. The board output tensors for all frames went to the workstation for scoring.
- The same FP16 LightGlue plan and the TinyNav pose solver ran on an RTX 4090 D workstation with Python 3.12, TensorRT 10.7, NumPy 1.26.4, OpenCV 4.11, SciPy 1.14.1 and Numba 0.61.2. Replay clears caches, checks misses and resets the OpenCV RNG to 17 before each pose solve. Reversing model order reproduced each pairs.csv byte for byte.
- Translation error is the norm of the error transform's translation and rotation error is its geodesic angle. Both use the later camera pose expressed in the earlier camera frame. Frame indices are zero-based. Each turns.csv contains the order trials for the rapid-turn subset. Each shuffled.csv contains trials for pairs whose threshold result changed between models. The subsets overlap.

| Orin median graph time (µs) | FP16 | INT8 | Decrease |
| --- | ---: | ---: | ---: |
| [Original input after rebuild](results/xyz/kc-rebuild.json) | 2237.00 | 1866.22 | 16.58% |
| [xyz](results/xyz/times-320x424.json) | 2248.09 | 1872.19 | 16.72% |
| [desk](results/desk/times-320x424.json) | 2247.65 | 1869.56 | 16.82% |

## Rebuild from source

The measurements derive from the [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) by J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. Source data and derived frame records are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include grayscale resampling, timestamp association, pose interpolation and aggregation. This branch includes no source images.

1. Follow steps 1–3 of the [board instructions](../README.md) in this checkout. Save the first timing JSON from the rebuilt plans on the original inputs as `kc-rebuild.json`. Keep both plans. On the workstation set `X` to an empty, writable directory outside the checkout. Download [xyz](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz) and [desk](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz) as `$X/xyz.tgz` and `$X/desk.tgz`. Compare SHA-256 values to the input JSON files above.
2. From the repository root with the workstation dependencies installed, run the first block. Confirm the reported image tensor hashes match those in the input JSON files.

```sh
set -eu
: "${X:?Set X to an absolute path outside the repository}"
U="$PWD"
B="$U/benchmarks/superpoint_int8"
T="$B/tum"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$X:$U:$T"
python "$B/extract_pose.py" "$U/tinynav/core/math_utils.py" "$X/replay_pose.py"
python "$T/test_tum.py"
python "$B/build_glue.py" "$U/tinynav/models/lightglue_fp16.onnx" "$X/lg.plan"
for s in xyz desk; do
  python "$T/tum_data.py" "$s" "$X/$s.tgz" "$X/$s"
done
```

3. For each sequence `s`, copy `$X/$s/kc-$s.npz` to the board as `images.npz` in a fresh directory with board.py, raw.plan and opt.plan. Run `python3 board.py main raw opt`. Copy raw-320x424.npz, opt-320x424.npz and times-320x424.json back to `$X/$s/`. Put the saved kc-rebuild.json in `$X/xyz/`.
4. In the same workstation shell, run both sequence replays. A fresh build can vary with hardware, calibration, software revisions and TensorRT tactic selection. The model and engine hashes record the measured builds.

```sh
for s in xyz desk; do
  python "$T/tum_replay.py" "$X/$s" "$X/lg.plan" "$X/$s/pairs.csv"
  python "$T/tum_replay.py" "$X/$s" "$X/lg.plan" "$X/$s/reversed.csv" --reverse
  cmp "$X/$s/pairs.csv" "$X/$s/reversed.csv"
  python "$T/tum_direct.py" "$X/$s" "$X/lg.plan"
  python "$T/tum_direct.py" "$X/$s" "$X/lg.plan" --fast
done
python "$T/tum_analyze.py" "$X" > "$X/summary.json"
python "$T/tum_turns.py" "$X"
```
