"""Build the same FP16 LightGlue matcher for both sides of the comparison."""

import argparse
import hashlib
from pathlib import Path

import tensorrt as trt


def build(src, out):
    model = src.read_bytes()
    if (
        hashlib.sha256(model).hexdigest()
        != "60da26e4ae7459f84746753b2d88ab578422eb6a962f5283b9e672136e34acc2"
    ):
        raise ValueError("Expected lightglue_fp16.onnx from LFS")
    if src.resolve() == out.resolve():
        raise ValueError("Use a different output path")
    logger = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(logger)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    p = trt.OnnxParser(net, logger)
    if not p.parse(model):
        raise RuntimeError([str(p.get_error(i)) for i in range(p.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    for i in (2, 3):
        net.get_input(i).dtype = trt.float16
    cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    for i in range(net.num_layers):
        layer = net.get_layer(i)
        if layer.name in [
            "/backbone/self_attn.0/inner_attn/Einsum",
            "/backbone/self_attn.0/inner_attn_1/Einsum",
        ]:
            layer.precision = trt.float16
    result = b.build_serialized_network(net, cfg)
    if result is None:
        raise RuntimeError("Failed to build LightGlue")
    out.write_bytes(bytes(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    build(args.src, args.dest)
