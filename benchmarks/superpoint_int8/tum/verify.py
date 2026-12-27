"""Verify the archived measurements on a CPU and locate the largest losses."""

from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np

from tum_analyze import MODES, ROOT, SPEC, audit, read
from tum_turns import summarize


def verify(root=ROOT):
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable assertions.")
    files = (root / "SHA256SUMS").read_text().splitlines()
    for line in files:
        expected, name = line.split("  ", 1)
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {name}")

    src = root / "results"
    report = audit(src)
    expected = json.loads((src / "summary.json").read_text())
    if report != expected:
        raise ValueError("Computed summary differs from results/summary.json")

    k = SPEC["lags"][0]
    pairs = []
    for name in SPEC["recordings"]:
        folder = src / name
        matrix = read(folder / "pairs.csv")
        meta = json.loads((folder / "input.json").read_text())
        assert meta["recording"] == name
        for lag, info in meta["counts"].items():
            assert (
                info["eligible"] + info["missing_pose"] + info["missing_depth"]
                == info["total"]
                == meta["frames"] - int(lag)
            )
        for r in matrix:
            assert 0 <= int(r["first"]) < int(r["last"]) < meta["frames"]
            t = 1000 * (float(r["end_s"]) - float(r["start_s"]))
            assert t > 0 and abs(t - float(r["gap_ms"])) < 0.002
            if int(r["lag"]) == k:
                pairs.append((name, r))
        for filename in ("shuffled.csv", "turns.csv"):
            for r in read(folder / filename):
                assert int(r["last"]) == int(r["first"]) + k
                assert r["mode"] in MODES
                assert int(r["inliers"]) <= int(r["matches"])
                hit = (
                    bool(int(r["ok"]))
                    and float(r["mm"]) <= 1000 * SPEC["translation_limit_m"]
                    and float(r["deg"]) <= SPEC["rotation_limit_deg"]
                )
                assert int(r["accept"]) == int(hit)
    for lag in SPEC["lags"]:
        q = report["pooled"][str(lag)]
        print(f"lag {lag:>2}   {q['count']:>4} pairs", end="    ")
        print(f"pass {q['fp16']['accepted']} -> {q['int8']['accepted']}", end="    ")
        print(f"lost {q['only_fp16']}    gained {q['only_int8']}")

    with TemporaryDirectory() as tmp:
        dest = copytree(src, Path(tmp) / "check")
        summarize(dest)
        for name in SPEC["recordings"]:
            path = Path(name) / "turn_summary.csv"
            original = read(src / path)
            actual = read(dest / path)
            assert len(original) == len(actual)
            for before, after in zip(original, actual):
                for key in before:
                    if key in ("median_mm", "median_deg"):
                        np.testing.assert_allclose(
                            float(before[key]), float(after[key]), rtol=1e-12
                        )
                    else:
                        assert before[key] == after[key]

    def delta(item):
        _, row = item
        return float(row["int8_mm"]) - float(row["fp16_mm"])

    solved = [p for p in pairs if all(int(p[1][m + "_ok"]) for m in MODES)]
    print(f"Three largest translation increases at lag {k} (mm)")
    for name, r in sorted(solved, key=delta, reverse=True)[:3]:
        print(
            f"{name} {r['first']} -> {r['last']}   "
            f"{float(r['fp16_mm']):.2f} -> {float(r['int8_mm']):.2f}    "
            f"PnP inliers {r['fp16_inliers']} -> {r['int8_inliers']}"
        )
    print(f"OK   {len(files)} checksums, paired summary and order replay")


if __name__ == "__main__":
    verify()
