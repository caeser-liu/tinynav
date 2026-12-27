"""Timing control only. Keep the candidate's graph/weights and strip all explicit quantizers."""

import sys
from pathlib import Path

import onnx


def strip(src, dest):
    if src.resolve() == dest.resolve():
        raise ValueError("Provide a new output file")
    model = onnx.load(src)
    graph = model.graph
    alias = {}
    keep = []
    for node in graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = alias.get(name, name)
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            alias[node.output[0]] = node.input[0]
        else:
            keep.append(node)
    if len(alias) != 38:
        raise ValueError("Expected 19 explicit Q/DQ pairs")
    del graph.node[:]
    graph.node.extend(keep)
    used = {name for node in keep for name in node.input}
    for value in list(graph.initializer):
        if value.name not in used:
            graph.initializer.remove(value)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, dest)


if __name__ == "__main__":
    strip(Path(sys.argv[1]), Path(sys.argv[2]))
