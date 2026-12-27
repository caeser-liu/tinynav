"""Copy only the two required, pinned upstream definitions into a standalone module."""

import ast
import hashlib
import sys
from pathlib import Path

EXPECTED = "067bcc799b35d68850c4c90d54d579935fe9b7fffe84ea29865b33a9d825c787"


def prepare(source, destination):
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError(
            "Use math_utils.py at e1a94d6a140163b9ce352ea00859fec60ad7fa9d"
        )
    text = raw.decode()
    lines = text.splitlines(keepends=True)
    names = ["process_keypoints", "estimate_pose"]
    bodies = []
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            first = min(item.lineno for item in [node] + node.decorator_list)
            bodies.append((node.name, "".join(lines[first - 1 : node.end_lineno])))
    if [name for name, _ in bodies] != names:
        raise ValueError("Missing pose routine")
    header = (
        "import cv2\nimport numpy as np\nfrom numba import njit\n"
        "from tinynav.core.func import lru_cache_numpy\n\n"
    )
    destination.write_text(
        header + "\n".join(body for _, body in bodies), encoding="utf-8"
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
