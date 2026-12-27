"""Time CUDA graphs and cold-key TinyNav calls on the TensorRT 10 workstation."""

import asyncio
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
from cuda import cudart as cu
from tinynav.core.models_trt import SuperPointTRT

ROOT = Path(os.environ["OROOT"])
PLAN = ROOT / "plans"
cv2.setNumThreads(1)


def cuda(res):
    err, *values = res
    if err != cu.cudaError_t.cudaSuccess:
        raise RuntimeError(res[0])
    if values:
        return values[0]


async def bench(models, frames, blocks=64, n=12):
    start, stop = [cuda(cu.cudaEventCreate()) for _ in range(2)]

    def run(m, x):
        np.copyto(m.inputs[0]["host"], x)
        m.inputs[1]["host"].fill(0.0005)
        if platform.machine() != "aarch64":
            for p in m.inputs:
                cuda(
                    cu.cudaMemcpyAsync(
                        p["device"],
                        p["host"].ctypes.data,
                        p["nbytes"],
                        cu.cudaMemcpyKind.cudaMemcpyHostToDevice,
                        m.stream,
                    )
                )
        cuda(cu.cudaEventRecord(start, m.stream))
        for i in range(n):
            cuda(cu.cudaGraphLaunch(m.graph_exec, m.stream))
        cuda(cu.cudaEventRecord(stop, m.stream))
        cuda(cu.cudaEventSynchronize(stop))
        return cuda(cu.cudaEventElapsedTime(start, stop)) * 1e3 / n

    keys = list(models)
    xs = [cv2.resize(x, (424, 320))[None, None] for x in frames]
    assert len(xs) >= blocks + 3
    assert all(m.input_shape == (320, 424) and m.graph_exec for m in models.values())
    assert len({x.tobytes()[::10] for x in frames}) == len(frames)
    out = {"version": trt.__version__, "shape": [320, 424], "inner": n, "blocks": []}
    for m in models.values():
        for x in frames[-3:]:
            await m.infer(x)
        for _ in range(4):
            run(m, xs[-1])
    for i in range(blocks):
        row = {}
        for k in keys if i % 2 == 0 else keys[::-1]:
            m = models[k]
            graph_us = run(m, xs[i])
            t = time.perf_counter_ns()
            sample = await m.infer(frames[i])
            wall_us = (time.perf_counter_ns() - t) / 1e3
            assert all(np.isfinite(x).all() for x in sample.values())
            row[k] = dict(batch_us=graph_us, single_infer_us=wall_us)
        out["blocks"].append({"data": row})
    cuda(cu.cudaEventDestroy(start))
    cuda(cu.cudaEventDestroy(stop))
    for k in keys:
        for metric in ("batch_us", "single_infer_us"):
            series = [x["data"][k][metric] for x in out["blocks"]]
            print(k, metric, np.percentile(series, [50, 95]).round(2))
    (ROOT / "times-native.json").write_text(json.dumps(out))


if __name__ == "__main__":
    items = sorted((ROOT / "data" / "test").glob("*_left.png"))
    seq = [cv2.imread(str(p), 0) for p in items]
    assert len(seq) == 160
    asyncio.run(bench({k: SuperPointTRT(str(PLAN / (k + ".plan"))) for k in sys.argv[1:]}, seq))
