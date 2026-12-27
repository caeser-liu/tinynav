"""Match the TensorRT 8 TopK preference for the timing control."""

import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
target = Path(sys.argv[2])
needle = "        if int8:\n            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)"
if src.count(needle) != 1 or target.resolve() == Path(sys.argv[1]).resolve():
    raise ValueError("Expected the benchmark revision of build_superpoint.py and a separate destination")
target.write_text(
    src.replace(needle, needle.replace("if int8:", 'if int8 or source.name=="control.onnx":'))
)
