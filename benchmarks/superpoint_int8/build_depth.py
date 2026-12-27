"""Build a fixed FP32 depth reference with the TinyNav Retinify shape profile."""

import hashlib
import sys
from pathlib import Path

import tensorrt as trt


def main(src, out):
    data = src.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "1a16cd9b2fcec5511983c27eee3d335898d4844bb12fa8da1c7d9d70300a2f31"
    ):
        raise ValueError("Use the LFS Retinify file from the target revision")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(data):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    for name in ("left", "right"):
        profile.set_shape(name, (1, 480, 544, 1), (1, 640, 544, 1), (1, 640, 848, 1))
    cfg.add_optimization_profile(profile)
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("Retinify build failed")
    out.write_bytes(bytes(plan))
    print("Retinify ready", len(bytes(plan)), "bytes")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
