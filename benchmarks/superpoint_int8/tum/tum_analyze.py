"""CPU-only audit of the paired trajectory increments. Requires Python 3.10+ and NumPy."""

import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "protocol.json").read_text())
MODES = ["fp16", "int8"]


def read(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return np.array([float(r[key]) if r[key] else np.nan for r in rows])


def stat(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return [None, None]
    return np.percentile(x, [50, 95]).round(6).tolist()


def summarize(rows):
    s = dict(
        count=len(rows),
        gap_ms=stat(values(rows, "gap_ms")),
        turn_deg=stat(values(rows, "turn_deg")),
    )
    if not rows:
        return s
    for m in MODES:

        def get(k):
            return values(rows, m + "_" + k)

        ok, accept, mm, deg = [get(q) for q in ["ok", "accept", "mm", "deg"]]
        assert np.all((ok == 1) | (ok == 0))
        assert np.array_equal(ok.astype(bool), np.isfinite(mm) & np.isfinite(deg))
        assert np.array_equal(
            accept,
            (ok == 1)
            & (mm <= 1000 * SPEC["translation_limit_m"])
            & (deg <= SPEC["rotation_limit_deg"]),
        )
        assert (get("inliers") <= get("matches")).all()
        s[m] = dict(
            solved=int(ok.sum()),
            accepted=int(accept.sum()),
            inliers=int(get("inliers").sum()),
            mm=stat(mm),
            deg=stat(deg),
        )
    a = values(rows, "fp16_accept") - values(rows, "int8_accept")
    s["only_fp16"] = int((a > 0).sum())
    s["only_int8"] = int((a < 0).sum())
    for k in ["mm", "deg"]:
        d = values(rows, "int8_" + k) - values(rows, "fp16_" + k)
        s["paired_" + k] = stat(d)
    return s


def geometric(rows):
    g = {}
    for mode in MODES:
        r = {
            k: int(values(rows, mode + "_" + k).sum())
            for k in ("matches", "depth", "px2", "px3")
        }
        assert r["px2"] <= r["px3"] <= r["depth"] <= r["matches"]
        r.update(
            rate_2px=round(100 * r["px2"] / r["depth"], 6),
            rate_3px=round(100 * r["px3"] / r["depth"], 6),
        )
        g[mode] = r
    return g


def timings(path):
    t = json.loads(path.read_text())
    assert t["shape"] == [320, 424] and len(t["blocks"]) == 64 and t["inner"] == 12
    raw, opt = [
        np.asarray(
            [
                [b["data"][m][k] for k in ("batch_us", "single_copy_us")]
                for b in t["blocks"]
            ]
        )
        for m in ("raw", "opt")
    ]
    assert np.all(raw > 0) and np.all(opt > 0)
    return dict(
        graph_us=[stat(m[:, 0]) for m in (raw, opt)],
        wall_us=[stat(m[:, 1]) for m in (raw, opt)],
        faster=int((opt[:, 0] < raw[:, 0]).sum()),
        reduction=round(100 * (1 - np.median(opt[:, 0]) / np.median(raw[:, 0])), 4),
        int8_convs=[len(t["int8"][k]) for k in ("raw", "opt")],
    )


def audit(base):
    primary = SPEC["lags"][0]
    result = {
        "timing": {"rebuild": timings(base / "xyz" / "kc-rebuild.json")},
        "sequence": {},
        "switches": [],
    }
    all_rows = []
    all_geom = []
    for name in SPEC["recordings"]:
        folder = base / name
        result["timing"][name] = timings(folder / "times-320x424.json")
        n = json.loads((folder / "input.json").read_text())["counts"]
        rows = read(folder / "pairs.csv")
        all_rows.extend(rows)
        by_lag = {}
        for k in SPEC["lags"]:
            pool = [r for r in rows if int(r["lag"]) == k]
            assert len(pool) == n[str(k)]["eligible"] == len({r["first"] for r in pool})
            assert all(
                int(p["last"]) - int(p["first"]) == k
                and abs(float(p["depth_ms"])) <= 1000 * SPEC["depth_max_s"]
                for p in pool
            )
            by_lag[str(k)] = summarize(pool)
        ref = [r for r in rows if int(r["lag"]) == primary]
        geo = read(folder / "geometry.csv")
        assert len(ref) == len(geo)
        for row, g in zip(ref, geo):
            for key in ["first", "last", "fp16_matches", "int8_matches"]:
                assert row[key] == g[key]
        all_geom.extend(geo)
        result["sequence"][name] = dict(lags=by_lag, geometry=geometric(geo))
        changed = [p for p in ref if p["fp16_accept"] != p["int8_accept"]]
        orders = read(folder / "shuffled.csv") if changed else []
        assert len(orders) == 2 * 128 * len(changed)
        for pair in changed:
            s = dict(recording=name, start=int(pair["first"]), end=int(pair["last"]))
            for m in MODES:
                checks = [
                    r for r in orders if r["first"] == pair["first"] and r["mode"] == m
                ]
                assert {int(p["seed"]) for p in checks} == set(range(17800, 17928))
                s[m] = dict(
                    original=int(pair[m + "_accept"]),
                    passed=int(values(checks, "accept").sum()),
                    deg=stat(values(checks, "deg")),
                    mm=stat(values(checks, "mm")),
                )
            result["switches"].append(s)
    result["pooled"] = {
        str(k): summarize([r for r in all_rows if int(r["lag"]) == k])
        for k in SPEC["lags"]
    }
    result["geometry"] = geometric(all_geom)
    cut = SPEC["fast_turn_deg"]
    result["turn"] = {
        str(fast): summarize(
            [
                r
                for r in all_rows
                if int(r["lag"]) == primary and (float(r["turn_deg"]) >= cut) == fast
            ]
        )
        for fast in [False, True]
    }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"),
            indent=2,
            allow_nan=False,
        )
    )
