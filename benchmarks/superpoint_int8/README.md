# SuperPoint INT8 on AGX Orin

This is the evidence branch for [the implementation](https://github.com/caeser-liu/tinynav/commit/2febf90de443eabb072eca8c9a94be290d00c505). The implementation is included in this checkout. Only the exporter, builder, opt-in model selection, tests and a short guide belong in the upstream patch. There are no engine binaries, weights or camera recordings here.

## Inspect the numbers first

From the checkout root, run the following with Python 3 and NumPy. No models, GPU or network are needed.

```sh
B=benchmarks/superpoint_int8
python "$B/analyze.py"
```

On an AGX Orin, the first run reduced median batch-one CUDA graph time by **15.51%**. Four runs, including two in reversed starting order, gave 256 paired comparisons. The INT8 engine was faster in all 256. The four runs reused the same pair of plans.

| Workload, microseconds | FP16 p50 | INT8 p50 | FP16 p95 | INT8 p95 |
|---|---:|---:|---:|---:|
| Orin graph, primary | 2234.58 | 1888.10 | 2246.24 | 1891.35 |
| Orin single call with host copies, primary | 2321.51 | 1973.54 | 2409.43 | 2056.27 |
| Orin graph, reversed | 2234.47 | 1858.99 | 2239.27 | 1861.16 |
| Orin graph, repeat | 2247.11 | 1859.38 | 2252.87 | 1862.42 |
| Orin graph, reversed again | 2236.45 | 1862.29 | 2242.00 | 1865.54 |
| RTX 4090 D graph | 503.26 | 418.13 | 523.93 | 436.07 |
| RTX 4090 D actual SuperPointTRT.infer | 712.61 | 623.21 | 770.31 | 669.63 |

- Board setup used L4T R35.4.1, CUDA 11.4, TensorRT 8.5.2.2, Python 3.8 and NumPy 1.17.4. Both engines were built on the target at 1x1x320x424. No clock or power settings were changed. The clock reads after each pair were 1300.5 MHz throughout the four runs. Model builds and graph capture are excluded.
- Each graph value in [the primary run](results/orin-0.csv) is a CUDA event interval divided by 12 individual graph launches. p95 is the percentile of 64 such means. Inputs are written before the event. Order flips every block with identical pixels on each side. Each separate wall time includes copying the resized frame to the mapped input, launching once, synchronizing and copying all outputs. A separate pass evaluates all 480 frames.
- On JetPack 5 the [board harness](board.py) uses TensorRT 8 bindings and mapped host buffers. It measures the engine and validates all I/O types. On the desktop, [desktop.py](desktop.py) uses TinyNav's wrapper and a different original camera frame on every timed call, including resize, cache-key computation, transfers and coordinate scaling. These scopes differ. Neither includes LightGlue or ROS.
- [Inspection](results/engine.json) found nine INT8 convolution layers in the compiled plan, including a fused pair of branches. The exporter marks ten kernels. Both score and descriptor projection heads stay in floating point.
- Additional timing control after the four main runs kept the candidate's rounded weights, border rewrite, descriptor rescaling and FP16 TopK preference, and removed all 19 Q/DQ pairs. In three rotated orders the median graph times were 2298-2357 us for this control, 2264-2271 us for the original, and 1871-1874 us for INT8. This checks whether the non-quantization changes alone explain the speedup. The control is for timing only.

## What survived quantization

Orin outputs were copied losslessly to an RTX 4090 D for scoring. The same FP16 LightGlue plan scored both sides in source coordinates, with the original validity masks. See [all 160 evaluated pairs](results/jetson-pairs.csv).

| Metric | Original | INT8 | Change |
|---|---:|---:|---:|
| Valid features across 480 inputs | 219532 | 219866 | +0.15% |
| Stereo inliers / matches | 49838 / 51929 | 49622 / 51693 | 99.57% of inliers retained |
| Stereo geometric consistency | 95.973% | 95.994% | +0.020 pp |
| Known warp inliers / matches | 47031 / 54286 | 46652 / 54059 | 99.19% of inliers retained |
| Known warp agreement | 86.636% | 86.298% | -0.337 pp |
| Descriptor norms outside 1 +/- 0.01 | 6 | 0 | No zero vectors on either side |

All outputs were finite and all valid points in bounds. Mean cosine similarity was 0.998318 on 206534 mutual nearest spatial neighbors within 3 px (94.08% of reference features). Discard invalid matches at both ends. Rectified stereo uses nonnegative disparity and vertical error at most 3 px. This is a geometric consistency proxy. For the known transform, compare predicted and actual locations at most 3 px apart after rotation, translation, mild perspective and a brightness change. See [the transforms and checks](glue.py).

[Evaluation thresholds](criteria.json) were fixed before running the final split. The block bootstrap in the analysis script resamples 20 contiguous groups of eight pairs with replacement 5000 times. Its descriptive 95% intervals for the changes are [-0.067, +0.113] pp for stereo and [-0.504, -0.150] pp for the known warp. There is a small, measurable warp loss. This is one recording, with no navigation trials, trajectory ground truth or safety claim. Extreme synthetic noise can increase detections sharply.

## Do the features still track motion?

[Step-by-step pose replay and order sensitivity](MOTION.md) reuse the AGX Orin outputs. TinyNav's PnP solver returned success on 159/159 temporal pairs in both paths. Median rotation gap to raw gyroscope integration was 0.258° for FP16 and 0.268° for INT8. The largest disagreement occurred during a 21° turn. Run `python "$B/analyze_motion.py"` with NumPy to inspect the measurements. This diagnostic does not establish trajectory accuracy.

## How do both versions compare to recorded ground truth?

The [TUM RGB-D replay](tum/README.md) checks 1,380 primary pairs using registered depth. Both paths solved every pair. The 95th percentile translation error rose from 47.83 to 63.29 mm on 86 rapid turns. Run `python -B benchmarks/superpoint_int8/tum/verify.py` from the repository root to inspect the measurements, including all changes across a 50 mm and 2° threshold.

## Reproduce from source

Use separate environments for offline calibration and target TensorRT. Saved TensorRT plans depend on hardware and versions. Run commands at the checkout root unless a new working directory is specified. Keep normal Python assertions enabled.

### 1. Prepare the reference recording

Use [UniflexAI's public sequence](https://huggingface.co/datasets/UniflexAI/rosbag2_go2_exposure_1k/tree/e34e2a7239e34a0bddd27eb72f7f49823edc86d1). The image extractor reads the two rectified infrared streams. The optional motion comparison also reads camera calibration and raw gyroscope samples.

```sh
set -eu
export OROOT="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$PWD"
B="$PWD/benchmarks/superpoint_int8"
M="$PWD/tinynav/models"
git lfs pull --include="tinynav/models/superpoint_fp16_dynamic.onnx,tinynav/models/lightglue_fp16.onnx"
mkdir -p "$OROOT/plans" "$OROOT/jetson" "$OROOT/board"
file=rosbag2_2025_08_07-12_35_39_0.db3
url=https://huggingface.co/datasets/UniflexAI/rosbag2_go2_exposure_1k/resolve/e34e2a7239e34a0bddd27eb72f7f49823edc86d1
curl -fL "$url/$file" -o "$OROOT/$file"
echo "20cf5b8a8392548b48466c14cf1e6ccf601c58a2742ed60de126420e7fad7f3d  $OROOT/$file" | sha256sum -c -
python "$B/readbag.py" "$OROOT/$file" "$OROOT/data"
python "$B/images.py" test
```

Of 3866 unique timestamp pairs, select 96 left images at indices 38-1121 for calibration, 64 pairs at 1314-2280 for development, and 160 pairs at 2551-3827 for evaluation. Sample evenly with integer linspace. The final set interleaves left, right and warped left. SHA-256 over the contiguous uint8 array of shape (480,320,424) is `93848a0e3dc3198a4c074a8da922a0da072809f6d8826ca22af3241a6633b1dc`.

### 2. Export once on a workstation

The tested calibration environment used Python 3.10, NumPy 1.26.4, ONNX 1.17.0, ONNX Runtime 1.20.1 (CPU), opencv-python-headless 4.11.0.86, PyTorch 2.6.0+cu124 and an RTX 4090 D. Point CAL_PY at that interpreter.

```sh
: "${CAL_PY:?Set CAL_PY to your calibration Python executable}"
make -C "$M" superpoint-int8-onnx PYTHON="$CAL_PY" SUPERPOINT_CALIB_DIR="$OROOT/data/cal"
sha256sum "$M/superpoint_int8.onnx"
cp "$M/superpoint_fp16_dynamic.onnx" "$OROOT/board/sp.onnx"
cp "$M/superpoint_int8.onnx" "$OROOT/board/int8.onnx"
cp "$OROOT/images-test.npz" "$OROOT/board/images.npz"
cp "$M/build_superpoint.py" "$B/board.py" "$OROOT/board/"
```

Two exports on the same software and GPU gave `3fc8e19dea6da27b7e0117c290f795c8b59e22d0a2e5310dfb8397f0a50e0a4b`. Other environments may differ. Only calibration pixels enter refinement. Keep the default 650 steps for this comparison.

### 3. Build both engines on Orin

Transfer the contents of `$OROOT/board` to an empty directory on the target. Run there with JetPack 5 TensorRT Python bindings, NumPy and libcudart available.

```sh
set -eu
python3 build_superpoint.py sp.onnx raw.plan
python3 build_superpoint.py int8.onnx opt.plan --int8
python3 board.py main raw opt
cp times-320x424.json primary.json
python3 board.py main opt raw skip
mv times-320x424.json round0.json
python3 board.py main raw opt skip
mv times-320x424.json round1.json
python3 board.py main opt raw skip
mv times-320x424.json round2.json
mv primary.json times-320x424.json
```

Copy `raw-320x424.npz`, `opt-320x424.npz`, `times-320x424.json` and the three round JSON files back to `$OROOT/jetson`. The NPZ files contain model outputs. Keep them local.

### 4. Score on the workstation

The desktop runtime used Python 3.12, TensorRT 10.7.0, cuda-python 12.6.2.post1, NumPy 1.26.4, the same OpenCV, async-lru 2.5.0, tyro 1.0.17, codetiming 1.4.0 and einops 0.8.2. Use the same workstation shell and directories as steps 1-2.

```sh
python "$B/build_glue.py" "$M/lightglue_fp16.onnx" "$OROOT/plans/lg.plan"
python "$B/eval.py" jetson raw opt
python "$M/build_superpoint.py" "$M/superpoint_fp16_dynamic.onnx" "$OROOT/plans/reference.plan"
python "$M/build_superpoint.py" "$M/superpoint_int8.onnx" "$OROOT/plans/public.plan" --int8
python "$B/desktop.py" reference public
python "$B/eval.py" native reference public
python "$B/evidence.py" "$OROOT/results"
python "$B/analyze.py" "$OROOT/results"
```

The recorded desktop reference used the project's FP16 profile and I/O contract. TensorRT can choose different tactics on a fresh build. Compare paired measurements and valid geometry across fresh builds. A second build in an empty directory passed both sets of quality thresholds and reproduced both Orin inlier totals exactly.

### 5. Optional timing control

On the workstation prepare the timing control with the reference FP16 builder and the candidate's TopK preference.

```sh
python "$B/control.py" "$M/superpoint_int8.onnx" "$OROOT/board/control.onnx"
python "$B/control_builder.py" "$M/build_superpoint.py" "$OROOT/board/control_build.py"
```

Move just these two extra files to the same Orin directory. Save the primary times before running any more timing blocks.

```sh
python3 control_build.py control.onnx control.plan
cp times-320x424.json primary.json
python3 board.py main raw control opt skip
mv times-320x424.json abc0.json
python3 board.py main control opt raw skip
mv times-320x424.json abc1.json
python3 board.py main opt raw control skip
mv times-320x424.json abc2.json
mv primary.json times-320x424.json
```

Transfer the three abc JSON files to `$OROOT/jetson` and repeat the last two commands in step 4.
