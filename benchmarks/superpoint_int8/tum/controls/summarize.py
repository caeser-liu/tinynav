"""Recompute all reported metrics from control.csv, without loading any models."""

from pathlib import Path
import csv
import sys
import numpy as np
import json

VARIANTS = "base spatial lm cauchy spatial_cauchy common ordered_common".split()
MODES = ["fp16", "int8"]


def metrics(a):
    ok = a["ok"] == 1
    q = a[ok]
    return [
        int(ok.sum()),
        int(a["accept"].sum()),
        *[
            round(float(v), 5)
            for metric in ("mm", "deg")
            for v in np.quantile(q[metric], [0.5, 0.95])
        ],
        round(float(np.median(a["us"])), 3),
    ]


def main(root):
    rows = np.genfromtxt(
        root / "control.csv",
        names=True,
        dtype=None,
        encoding="utf8",
        delimiter=",",
        autostrip=True,
    )
    allrows = {}
    for mode in MODES:
        for v in VARIANTS:
            allrows[mode, v] = rows[(rows["mode"] == mode) & (rows["variant"] == v)]
    b = allrows["fp16", "base"]
    key = np.array(list(zip(b["scene"], b["first"], b["last"])), dtype=object)
    rot = set(b["scene"]) == {"rpy"}
    total = 2122 if rot else 4138
    if len(b) != total or len(set(map(tuple, key))) != total:
        raise ValueError("Incomplete run")
    for (mode, v), a in allrows.items():
        for col in ["scene", "first", "last", "turn", "lag", "common"]:
            if not np.array_equal(b[col], a[col]):
                raise ValueError((mode, v, col))
        if not np.all(a["last"] - a["first"] == b["lag"]):
            raise ValueError("lag mismatch")
        if not np.all(
            a["accept"] == ((a["ok"] == 1) & (a["mm"] <= 50) & (a["deg"] <= 2))
        ):
            raise ValueError("accept mismatch")
    groups = {
        "lag3": b["lag"] == 3,
        "turn3": (b["lag"] == 3) & (b["turn"] >= 5),
        "other3": (b["lag"] == 3) & (b["turn"] < 5),
        "xyz3": (b["lag"] == 3) & (b["scene"] == "xyz"),
        "desk3": (b["lag"] == 3) & (b["scene"] == "desk"),
        "lag1": b["lag"] == 1,
        "lag9": b["lag"] == 9,
    }
    if rot:
        del groups["desk3"], groups["xyz3"]
        expected = [709, 713, 700]
    else:
        expected = [1380, 1385, 1373]
    if [int(groups[k].sum()) for k in ["lag3", "lag1", "lag9"]] != expected:
        raise ValueError("Wrong lag counts")
    out = {}
    for title, mask in groups.items():
        x = {"n": int(mask.sum()), "stats": {}, "order": {}}
        for v in VARIANTS:
            pair = [allrows[m, v][mask] for m in MODES]
            ok1, ok2 = [a["accept"] > 0 for a in pair]
            valid = (pair[0]["ok"] > 0) & (pair[1]["ok"] > 0)
            da = np.abs(pair[0]["mm"][valid] - pair[1]["mm"][valid])
            x["stats"][v] = dict(zip(MODES, map(metrics, pair)))
            x["stats"][v].update(
                lost=int((ok1 & ~ok2).sum()),
                gained=int((ok2 & ~ok1).sum()),
                p95_abs_gap_mm=round(float(np.quantile(da, 0.95)), 5),
            )
            if v == "ordered_common":
                for k in ("ok", "accept", "mm", "deg", "initial_inliers"):
                    assert np.array_equal(pair[0][k], pair[1][k], equal_nan=True)
        for mode in MODES:
            y = allrows[mode, "base"][mask]
            x[mode + "_shared_pct"] = round(
                100 * float(y["common"].sum() / y["depth"].sum()), 3
            )
            for v, s in [
                ("base", "spatial"),
                ("cauchy", "spatial_cauchy"),
                ("base", "cauchy"),
            ]:
                p, q = (allrows[mode, z][mask] for z in [v, s])
                ok1, ok2 = (u["accept"] > 0 for u in (p, q))
                valid = (p["ok"] > 0) & (q["ok"] > 0)
                diff = q["mm"][valid] - p["mm"][valid]
                x["order"][mode + "_" + v + "_" + s] = dict(
                    lost=int((ok1 & ~ok2).sum()),
                    gained=int((ok2 & ~ok1).sum()),
                    improved_mm=int((diff < 0).sum()),
                    worse_mm=int((diff > 0).sum()),
                    abs_gap_p95_mm=round(float(np.quantile(np.abs(diff), 0.95)), 4),
                )
        out[title] = x
    out["columns"] = [
        "solved",
        "pass",
        "translation_median_mm",
        "translation_p95_mm",
        "rotation_median_deg",
        "rotation_p95_deg",
        "median_step_us",
    ]
    with open(root / "metrics.json", "w") as f:
        json.dump(out, f, allow_nan=False, indent=2)
        f.write("\n")
    with open(root / "fast.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        labels = ["scene", "first", "last", "turn", "common", "fp_depth", "int_depth"]
        cols = ["mm", "deg", "accept"]
        w.writerow(
            labels
            + [m + "_" + v + "_" + c for m in MODES for v in VARIANTS for c in cols]
        )
        for j in np.where(groups["turn3"])[0]:
            z = b[j]
            w.writerow(
                [
                    z["scene"],
                    z["first"],
                    z["last"],
                    z["turn"],
                    z["common"],
                    z["depth"],
                    allrows["int8", "base"][j]["depth"],
                ]
                + [allrows[m, v][j][c] for m in MODES for v in VARIANTS for c in cols]
            )
    print("VERIFIED", len(rows), {k: int(m.sum()) for k, m in groups.items()})
    for title in ("lag3", "turn3", "lag1", "lag9"):
        print(
            title,
            [
                (v, *[out[title]["stats"][v][m][1:4] for m in MODES])
                for v in VARIANTS[:5]
            ],
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
