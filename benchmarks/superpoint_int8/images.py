import os
import sys
from pathlib import Path

import cv2
import numpy as np

from glue import view

if __name__ == "__main__":
    root = Path(os.getenv("OROOT"))
    split = sys.argv[1]
    frames = []
    for i, path in enumerate(sorted((root / "data" / split).glob("*left.png"))):
        l = cv2.imread(str(path), 0)
        r = cv2.imread(str(path).replace("_left.png", "_right.png"), 0)
        a, _ = view(l, i)
        frames.extend([l, r, a])
    if not frames:
        raise ValueError(split)
    assert split in ("dev", "test") and len(frames) == {"dev": 192, "test": 480}[split]
    data = np.stack([cv2.resize(x, (424, 320)) for x in frames])
    print(data.shape)
    np.savez(root / f"images-{split}.npz", main=data)
