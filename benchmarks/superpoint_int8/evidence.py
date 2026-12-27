"""Compact counters and latencies for review. Usage: python evidence.py OUTDIR."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np


def get(path):
    return json.loads(path.read_text())


def table(target, rows):
    with target.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_quality(root, platform, out):
    dump = get(root / f"results-{platform}-test.json")
    names = ("raw", "opt") if platform == "jetson" else ("reference", "public")
    base, candidate = [dump[n] for n in names]
    assert len(base) == len(candidate) == 160
    rows = []
    for a, b in zip(base, candidate):
        assert a["pair"] == b["pair"] == len(rows)
        points, other, close, same, dot, _, _ = np.sum(b["agreement"], axis=0)
        row = dict(
            pair=a["pair"],
            fp16_points=int(points),
            int8_points=int(other),
            mutual3px=int(close),
            identical=int(same),
            sum_cosine=round(float(dot), 8),
        )
        for tag, data in [("fp16", a), ("int8", b)]:
            for kind in ("stereo", "warp"):
                row[f"{tag}_{kind}_valid"] = data[kind][1]
                row[f"{tag}_{kind}_3px"] = data[kind][2]
            row[f"{tag}_norm_outliers"] = sum(z[0] for z in data["norm"])
        rows.append(row)
    table(out / (platform + "-pairs.csv"), rows)


def write_time(path, out):
    result = get(path)
    rows = []
    for i, x in enumerate(result["blocks"]):
        for j, (name, m) in enumerate(x["data"].items()):
            r = dict(block=i, order=j, plan=name)
            r.update({k: round(v, 5) for k, v in m.items()})
            if "status" in x:
                r["clock_hz"] = x["status"]["clk"]
                r["temperature_mC"] = x["status"]["temp"]
            rows.append(r)
    assert len(rows) >= 128
    table(out, rows)


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    for platform in ("jetson", "native"):
        write_quality(root, platform, out)
    write_time(root / "times-native.json", out / "desktop-latency.csv")
    source = root / "jetson"
    for i, src in enumerate(["times-320x424.json", "round0.json", "round1.json", "round2.json"]):
        if (source / src).exists():
            write_time(source / src, out / f"orin-{i}.csv")
    for i in range(3):
        path = source / f"abc{i}.json"
        if path.exists():
            write_time(path, out / f"control-{i}.csv")
    baseline = get(source / "times-320x424.json")
    assert not baseline["int8"]["raw"] and len(baseline["int8"]["opt"]) > 0
    info = {k: v for k, v in baseline.items() if k != "blocks"}
    (out / "engine.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(os.environ["OROOT"]), Path(sys.argv[1]))
