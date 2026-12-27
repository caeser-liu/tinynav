"""Secondary sensitivity check. Each of 128 orders takes every fast-turn pair once."""

from pathlib import Path
from collections import defaultdict
import csv
import sys
import numpy as np
from tum_analyze import SPEC, MODES, read, values


def make(folder):
    source = read(folder / "pairs.csv")
    selected = {
        int(x["first"])
        for x in source
        if int(x["lag"]) == 3 and float(x["turn_deg"]) >= SPEC["fast_turn_deg"]
    }
    groups = defaultdict(list)
    for r in read(folder / "turns.csv"):
        groups[(int(r["first"]), r["mode"])].append(r)
    assert len(groups) == 2 * len(selected)
    out = []
    for i in sorted(selected):
        for mode in MODES:
            rows = groups[(i, mode)]
            assert [int(r["seed"]) for r in rows] == list(range(17800, 17928))
            out.append(
                dict(
                    first=i,
                    last=i + 3,
                    mode=mode,
                    solves=int(values(rows, "ok").sum()),
                    accepted=int(values(rows, "accept").sum()),
                    median_mm=float(np.nanmedian(values(rows, "mm"))),
                    median_deg=float(np.nanmedian(values(rows, "deg"))),
                )
            )
    with (folder / "turn_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


def summarize(root):
    combined = []
    for name in SPEC["recordings"]:
        f = root / name
        if (f / "turns.csv").is_file():
            make(f)
        rows = read(f / "turn_summary.csv")
        valid = [
            r
            for r in read(f / "pairs.csv")
            if int(r["lag"]) == 3 and float(r["turn_deg"]) >= SPEC["fast_turn_deg"]
        ]
        for m in MODES:
            assert [int(x["first"]) for x in rows if x["mode"] == m] == [
                int(x["first"]) for x in valid
            ]
        combined.extend(rows)
    for mode in MODES:
        rows = [r for r in combined if r["mode"] == mode]
        print(
            mode,
            len(rows),
            int(values(rows, "solves").sum()),
            int(values(rows, "accepted").sum()),
            "order-sensitive",
            int(
                np.sum(
                    (values(rows, "accepted") > 0) & (values(rows, "accepted") < 128)
                )
            ),
        )
        for k in ["median_mm", "median_deg"]:
            print(k, np.percentile(values(rows, k), [50, 95]).round(5).tolist())


if __name__ == "__main__":
    summarize(
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results")
    )
