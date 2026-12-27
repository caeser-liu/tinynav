"""Create a local timing fixture from frozen PnP starts and compare references."""

import csv
import struct
import json
import sys
from pathlib import Path

import numpy as np
import cv2

from order_controls import MODES, pnp, refit, score


def main(root):
    cv2.setNumThreads(1)
    with (root / "control.csv").open() as f:
        table = {
            (p["scene"], int(p["first"]), p["mode"]): p
            for p in csv.DictReader(f)
            if p["variant"] == "cauchy" and p["lag"] == "3"
        }
    count = 0
    rec = []
    with (root / "inputs.bin").open("wb") as o:
        o.write(b"PNPTEST1")
        for scene in ("desk", "xyz"):
            with np.load(root / f"{scene}-3.npz", allow_pickle=False) as f:
                g, Z, ix, pairs = (f[k] for k in ("gt", "match", "ix", "pairs"))
            for j, (first, last) in enumerate(pairs):
                for h, mode in enumerate(MODES):
                    p = table[scene, first, mode]
                    start = ix[2 * j + h]
                    end = ix[2 * j + h + 1]
                    points = Z[start:end]
                    a = pnp(points)
                    assert a is not None
                    history = []
                    b = refit(points, a, history)
                    mm, deg, accept = score(b, g[j])[2:]
                    assert (
                        abs(mm - float(p["mm"])) < 1e-7
                        and abs(deg - float(p["deg"])) < 1e-7
                    )
                    assert accept == int(p["accept"])
                    assert np.all(np.diff(history) < 0)
                    o.write(
                        struct.pack(
                            "<IIII",
                            len(points),
                            h,
                            int(float(p["turn"]) >= 5),
                            len(history) - 1,
                        )
                    )
                    for v in (a, b):
                        o.write(np.vstack(v[:2]).ravel().astype("<f8").tobytes())
                    o.write(points[:, :5].astype("<f4").tobytes())
                    rec.append((len(points), len(history) - 1))
                    count += 1
    assert count == len(table) == 2760
    print(
        json.dumps(
            dict(
                rows=count,
                valid=int(np.sum(np.array(rec)[:, 0])),
                steps=np.bincount(np.array(rec)[:, 1], minlength=4).tolist(),
            )
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
