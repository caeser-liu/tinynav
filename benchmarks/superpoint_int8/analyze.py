"""Read only public CSV files. NumPy 1.26.4. No GPU, models or rosbag required."""

import csv
import sys
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def times(path):
    rows = read(path)
    labels = sorted({r["plan"] for r in rows})
    assert len(rows) == 64 * len(labels)
    print(path.stem)
    for name in labels:
        group = [r for r in rows if r["plan"] == name]
        assert [int(x["block"]) for x in group] == list(range(64))
        print(name, end="  ")
        for key in ("batch_us", "single_copy_us", "single_infer_us"):
            if key in group[0]:
                a = np.array([float(r[key]) for r in group])
                assert np.isfinite(a).all() and min(a) > 0
                print(key, "p50 p95", *np.percentile(a, [50, 95]).round(2), end="  ")
        print()
    if path.name.startswith("orin-"):
        raw, opt = [
            np.array([float(r["batch_us"]) for r in rows if r["plan"] == k]) for k in ("raw", "opt")
        ]
        print(
            "median reduction %",
            round(100 * (1 - np.median(opt) / np.median(raw)), 3),
            "wins",
            int((opt < raw).sum()),
            "/",
            len(raw),
        )
        assert (np.percentile(opt, [50, 95]) < np.percentile(raw, [50, 95])).all()


def quality(path):
    rows = read(path)
    assert len(rows) == 160

    def get(k):
        return np.array([float(x[k]) for x in rows])

    ref = get("fp16_points").sum()
    new = get("int8_points").sum()
    shared = get("mutual3px").sum()
    cos = get("sum_cosine").sum() / shared
    print(path.stem, "points", int(ref), int(new), "mutual", int(shared), "cos", round(cos, 6))
    assert 0.95 <= new / ref <= 1.05 and cos >= 0.99
    for k, tolerance in (("stereo", 1.0), ("warp", 1.5)):
        columns = np.array([[get(f"{t}_{k}_{f}") for f in ("3px", "valid")] for t in ("fp16", "int8")])
        summed = columns.sum(-1)
        score = 100 * summed[:, 0] / summed[:, 1]
        change = score[1] - score[0]
        retained = 100 * summed[1, 0] / summed[0, 0]
        assert change >= -tolerance and retained >= 95
        # Contiguous groups of 8 ordered pairs. Descriptive only for this one sequence.
        idx = np.random.default_rng(168).integers(0, 20, size=(5000, 20))
        draws = columns.reshape(2, 2, 20, 8).sum(-1)[:, :, idx].sum(-1)
        values = 100 * draws[:, 0] / draws[:, 1]
        lo, hi = np.percentile(values[1] - values[0], [2.5, 97.5])
        print(
            k,
            summed.astype(int).tolist(),
            score.round(4),
            "delta (pp)",
            round(change, 4),
            "block bootstrap",
            round(lo, 4),
            round(hi, 4),
            "inliers retained %",
            round(retained, 3),
        )


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
    for path in sorted(folder.glob("*.csv")):
        if path.name.endswith("-pairs.csv"):
            quality(path)
        else:
            times(path)
