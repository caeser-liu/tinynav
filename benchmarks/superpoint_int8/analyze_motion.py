"""Inspect the sensor alignment and the visual-motion comparison using NumPy only."""

import sys
from pathlib import Path

import numpy as np


def quant(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return "n/a"
    return ", ".join(f"{q:.4f}" for q in np.percentile(x, [50, 95, 100]))


def describe(p):
    a = np.genfromtxt(p, names=True, dtype=float, delimiter=",")
    if len(a) != 159 or not np.array_equal(a["step"], np.arange(1, 160)):
        raise ValueError("Expected 159 consecutive transitions")
    if (
        a["first"][0] != 2551
        or a["last"][-1] != 3827
        or np.any(a["first"][1:] != a["last"][:-1])
        or not np.all((a["last"] > a["first"]) & (a["elapsed_ms"] > 0))
    ):
        raise ValueError("Missing or unordered transitions")
    if not np.isfinite(a["gyro_turn_deg"]).all():
        raise ValueError("Missing sensor measurement")
    turns = a["gyro_turn_deg"] >= 2.0
    print(
        "Turn subset", turns.sum(), "of", len(a), ". All summaries use p50, p95, max."
    )
    print("Gyro turn (deg)", quant(a["gyro_turn_deg"]))
    print("Interval (ms)", quant(a["elapsed_ms"]))
    for k in ("fp16", "int8"):
        ok = a[k + "_ok"] == 1
        if not np.all(np.isin(a[k + "_ok"], [0, 1])):
            raise ValueError("Invalid status")
        m = a[k + "_matches"]
        n = a[k + "_inliers"]
        if not np.all((m >= n) & (n >= 0) & (m <= 512)) or np.any(n[~ok]):
            raise ValueError("Invalid count")
        print(
            k,
            "success",
            ok.sum(),
            "inliers",
            int(n.sum()),
            "of",
            int(m.sum()),
            "matches",
        )
        for col in ("gyro_gap_deg", "magnitude_gap_deg", "inverse_gap_deg"):
            x = a[k + "_" + col]
            if not np.array_equal(ok, np.isfinite(x)) or not np.all(
                (x[ok] >= 0) & (x[ok] <= 180)
            ):
                raise ValueError("Expected angles for successful steps only")
            print(" ", col, quant(x), " | turns", quant(x[turns]))
    good = (a["fp16_ok"] == 1) & (a["int8_ok"] == 1)
    for col in ("between_deg", "between_mm"):
        if not np.array_equal(good, np.isfinite(a[col])) or np.any(a[col][good] < 0):
            raise ValueError("Bad paired motion")
        print(col, quant(a[col]))
    common = a[good]
    for row in common[np.argsort(common["between_deg"])[::-1][:3]]:
        print(
            f"step {int(row['step']):3d}: spread={row['between_deg']:.4f} deg, "
            f"gyro gaps {row['fp16_gyro_gap_deg']:.4f}/{row['int8_gyro_gap_deg']:.4f}, "
            f"inliers {int(row['fp16_inliers'])}/{int(row['int8_inliers'])}"
        )


def describe_order(p):
    a = np.genfromtxt(p, names=True, encoding="utf8", dtype=None, delimiter=",")
    if len(a) == 0:
        raise ValueError("Empty order sensitivity file")
    for i in np.unique(a["step"]):
        for k in ("fp16", "int8"):
            b = a[(a["step"] == i) & (a["model"] == k)]
            if sorted(b["seed"].tolist()) != list(range(1, 65)):
                raise ValueError("Incomplete order sweep")
            ok = b["ok"] == 1
            print(
                int(i),
                k,
                "success",
                int(ok.sum()),
                "inliers",
                quant(b["inliers"][ok]),
                "| to original (deg)",
                quant(b["to_original_deg"][ok]),
                "| to gyro (deg)",
                quant(b["to_gyro_deg"][ok]),
            )


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).parent / "motion_results" / "motion.csv"
    )
    describe(path)
    orders = Path(sys.argv[2]) if len(sys.argv) > 2 else path.with_name("order.csv")
    if orders.exists():
        describe_order(orders)
