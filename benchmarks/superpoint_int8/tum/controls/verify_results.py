"""CPU-only validation for all exported rows. Requires Python 3.11 and NumPy."""

from pathlib import Path
import csv
from statistics import median
import json
from tempfile import TemporaryDirectory
from hashlib import sha256
from shutil import copyfile
import summarize


def verify(root):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        if sha256((root / name).read_bytes()).hexdigest() != h:
            raise ValueError("Hash differs for " + name)
    count = 0
    for key, scenes in [("original", ["desk", "xyz"]), ("rotation", ["rpy"])]:
        folder = root / "results" / key
        src = folder / "control.csv"
        with TemporaryDirectory() as t:
            p = Path(t)
            copyfile(src, p / "control.csv")
            summarize.main(p)
            a = json.loads((p / "metrics.json").read_text())
            b = json.loads((folder / "metrics.json").read_text())
            if a != b:
                raise ValueError("Aggregate changed")
            with (folder / "fast.csv").open() as left, (p / "fast.csv").open() as right:
                assert list(csv.reader(left)) == list(csv.reader(right))
        table = {}
        for scene in scenes:
            path = folder / (scene + "-pairs.csv")
            with path.open(newline="") as f:
                for m in csv.DictReader(f):
                    k = (scene, m["first"], m["last"])
                    assert k not in table
                    table[k] = m
        seen = set()
        with src.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["variant"] != "base":
                    continue
                k = (row["scene"], row["first"], row["last"])
                t = table[k]
                assert t["lag"] == row["lag"] and t["turn_deg"] == row["turn"]
                mode = row["mode"]
                assert (k, mode) not in seen
                seen.add((k, mode))
                for f1, f2 in [
                    ("ok", "ok"),
                    ("accept", "accept"),
                    ("inliers", "initial_inliers"),
                    ("deg", "deg"),
                    ("mm", "mm"),
                ]:
                    u = t[mode + "_" + f1]
                    v = row[f2]
                    if u == v == "":
                        continue
                    assert abs(float(u) - float(v)) <= 1.0e-7, (k, mode, f1)
        assert len(seen) == 2 * len(table)
        count += len(seen)
    runs = json.loads((root / "results" / "timing.json").read_text())
    for trial in runs["orin"] + [runs["workstation"]]:
        assert trial["rows"] == 2760 and trial["runs"] == 7
        assert trial["step_mismatches"] == 0
        assert 0 <= trial["max_translation_m"] < 1e-8
        assert 0 <= trial["max_rvec_norm_rad"] < 1e-8
        for x in ("fp16_all", "int8_all", "fp16_turn", "int8_turn"):
            assert 0 < trial[x]["p50_us"] <= trial[x]["p95_us"]
    g = json.loads((root / "results" / "rotation" / "timings.json").read_text())
    assert len(g) == 3
    for run, expected in zip(g, [22.161, 21.791, 21.868]):
        assert run["inner"] == 12 and len(run["blocks"]) == 64
        assert run["version"] == "8.5.2.2" and run["shape"] == [320, 424]
        assert not run["int8"]["raw"] and len(run["int8"]["opt"]) > 0
        raw, opt = [
            median(b["data"][name]["batch_us"] for b in run["blocks"])
            for name in ("raw", "opt")
        ]
        pct = 100.0 * (1 - opt / raw)
        assert abs(pct - expected) < 0.00051
        print(f"Graph medians {raw:.3f} and {opt:.3f} us, saving {pct:.3f}%")
    assert count == 12520
    print("Recomputed order controls and verified", count, "original solver calls.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
