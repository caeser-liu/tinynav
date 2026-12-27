"""Smoke and latency checks for an Orin with JetPack 5, using mapped host buffers."""

import ctypes as C
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt

rt = C.CDLL("libcudart.so")
P = C.c_void_p
logger = trt.Logger(trt.Logger.WARNING)


def call(name, *args):
    err = getattr(rt, "cuda" + name)(*args)
    if err:
        raise RuntimeError("cuda%s returned %d" % (name, err))


def create(name, *args):
    result = P()
    call(name, C.byref(result), *args)
    return result


def load(name):
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(Path(name + ".plan").read_bytes())
    if engine is None:
        raise ValueError(name)
    return runtime, engine


class Graph:
    def __init__(self, name, hw):
        self.name = name
        self.runtime, engine = load(name)
        self.engine = engine
        ctx = engine.create_execution_context()
        self.ctx = ctx
        self.stream = create("StreamCreateWithFlags", 1)
        self.a = create("EventCreate")
        self.b = create("EventCreate")
        self.shape = (1, 1) + tuple(hw)
        self.ptrs, self.bindings = [], []
        self.buf = {}
        self.outputs = []
        idx = engine.get_binding_index("image")
        if not ctx.set_binding_shape(idx, self.shape):
            raise ValueError(self.shape)
        io = {}
        for i in range(engine.num_bindings):
            key = engine.get_binding_name(i)
            shape = tuple(ctx.get_binding_shape(i))
            if min(shape) < 1:
                raise ValueError((key, shape))
            dtype = np.dtype(trt.nptype(engine.get_binding_dtype(i)))
            n = int(np.prod(shape)) * dtype.itemsize
            p = create("HostAlloc", C.c_size_t(n), 2)
            self.ptrs.append(p)
            arr = np.ctypeslib.as_array((C.c_uint8 * n).from_address(p.value)).view(dtype).reshape(shape)
            arr.fill(0)
            self.buf[key] = arr
            self.bindings.append(create("HostGetDevicePointer", p, 0).value)
            if not engine.binding_is_input(i):
                self.outputs.append(key)
            io[key] = [list(shape), dtype.name]
        self.buf["keypoint_threshold"].fill(0.0005)
        self.io = io
        for k in ("image", "keypoint_threshold", "kpts", "scores", "descps", "mask"):
            if k not in io:
                raise ValueError(io)
        if [io[x][1] for x in ("image", "keypoint_threshold", "kpts", "scores", "descps", "mask")] != [
            "uint8",
            "float32",
            "float32",
            "float32",
            "float16",
            "bool",
        ]:
            raise ValueError(io)
        if not ctx.execute_async_v2(self.bindings, self.stream.value):
            raise RuntimeError("warmup failed")
        call("StreamSynchronize", self.stream)
        call("StreamBeginCapture", self.stream, 0)
        if not ctx.execute_async_v2(self.bindings, self.stream.value):
            raise RuntimeError("capture failed")
        graph = P()
        call("StreamEndCapture", self.stream, C.byref(graph))
        self.executable = create("GraphInstantiate", graph, None, None, C.c_size_t(0))
        call("GraphDestroy", graph)
        self.run(self.buf["image"])
        insp = engine.create_engine_inspector()
        insp.execution_context = ctx
        txt = insp.get_engine_information(trt.LayerInformationFormat.JSON)
        Path(name + "-%dx%d.json" % hw).write_text(txt)
        self.int8 = []
        for layer in json.loads(txt)["Layers"]:
            if isinstance(layer, dict) and "conv" in layer.get("LayerType", "").lower():
                s = layer.get("Inputs", [{}])[0].get("Format/Datatype", "").lower()
                if "int8" in s and "uint8" not in s:
                    self.int8.append(layer["Name"][:96])
        print(name, hw, "actual INT8 convs", len(self.int8), "I/O", io, flush=True)

    def run(self, img, repeat=1, copy=False):
        np.copyto(self.buf["image"], img)
        call("EventRecord", self.a, self.stream)
        for _ in range(repeat):
            call("GraphLaunch", self.executable, self.stream)
        call("EventRecord", self.b, self.stream)
        call("EventSynchronize", self.b)
        elapsed = C.c_float()
        call("EventElapsedTime", C.byref(elapsed), self.a, self.b)
        if copy:
            return {k: self.buf[k][0].copy() for k in self.outputs}
        return elapsed.value * 1000 / repeat

    def close(self):
        call("StreamSynchronize", self.stream)
        call("GraphExecDestroy", self.executable)
        for event in (self.a, self.b):
            call("EventDestroy", event)
        call("StreamDestroy", self.stream)
        for addr in self.ptrs:
            call("FreeHost", addr)


def status():
    row = {}
    for key, path in [
        ("gpu", "/sys/devices/gpu.0/load"),
        ("temp", "/sys/class/thermal/thermal_zone1/temp"),
        ("clk", "/sys/devices/gpu.0/devfreq/17000000.ga10b/cur_freq"),
    ]:
        if Path(path).is_file():
            row[key] = Path(path).read_text().strip()
    return row


def compare(names, hw, data, blocks, inner):
    print("begin", names, hw, "TensorRT", trt.__version__, "numpy", np.__version__, status(), flush=True)
    nets = [Graph(k, hw) for k in names]
    if len(nets) >= 2 and nets[0].io != nets[1].io:
        raise ValueError("interface changed")
    tags = "%dx%d" % hw
    result = {
        "version": trt.__version__,
        "shape": hw,
        "io": nets[0].io,
        "int8": {m.name: m.int8 for m in nets},
        "inner": inner,
        "blocks": [],
    }
    for m in nets:
        m.run(data[0], repeat=45)
    with Path("times-" + tags + ".json").open("w") as f:
        for i in range(blocks):
            row = {}
            for m in nets if i % 2 == 0 else nets[::-1]:
                src = data[i % len(data)]
                graph = m.run(src, repeat=inner)
                t = time.perf_counter_ns()
                sample = m.run(src, copy=True)
                wall = (time.perf_counter_ns() - t) / 1000
                if not np.isfinite(sample["scores"]).all():
                    raise ValueError("non-finite scores")
                row[m.name] = {"batch_us": graph, "single_copy_us": wall}
            result["blocks"].append({"data": row, "status": status()})
        for m in nets:
            times = np.array(
                [[b["data"][m.name][k] for b in result["blocks"]] for k in ("batch_us", "single_copy_us")]
            )
            print(
                m.name, "p50/p95 us", np.percentile(times, [50, 95], axis=1).round(2).tolist(), flush=True
            )
        json.dump(result, f)
    for m in nets:
        if "skip" not in sys.argv:
            out = [m.run(x, copy=True) for x in data]
            arrays = {k: np.stack([z[k] for z in out]) for k in m.outputs}
            if not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError("non-finite outputs")
            np.savez("%s-%s.npz" % (m.name, tags), **arrays)
            print(m.name, "valid", int(arrays["mask"].sum()), flush=True)
        m.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    names = [v for v in sys.argv[2:] if v != "skip"]
    with np.load("images.npz", allow_pickle=False) as frames:
        dims = [("main", (320, 424)), ("min", (240, 272)), ("real", (240, 424)), ("looper", (320, 272))]
        for i, (tag, hw) in enumerate(
            dims[:1] if mode in ("one", "main") else dims[1:2] if mode == "small" else dims
        ):
            if tag in frames:
                count = 64 if i == 0 and mode in ("final", "main", "small") else 12
                data = frames[tag] if mode in ("final", "main", "small") else frames[tag][:6]
                compare(names, hw, data, count, 12 if mode in ("final", "main", "small") else 6)
