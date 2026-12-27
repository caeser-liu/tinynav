"""Paired order and solver controls on frozen matched pixels. CPU only."""

from pathlib import Path
import csv
import argparse
from time import perf_counter_ns
import cv2
import numpy as np

K = np.array([[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]])
MODES = ("fp16", "int8")


def pnp(m):
    if len(m) < 6:
        return None
    cv2.setRNGSeed(17)
    ok, r, t, ids = cv2.solvePnPRansac(
        m[:, :3].copy(),
        m[:, 3:5].copy(),
        K,
        None,
        reprojectionError=2.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    return (r, t, ids.ravel()) if ok else None


def transform(f):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(f[0])[0]
    T[:3, 3] = f[1].reshape(3)
    return T


def score(f, ref):
    if f is None:
        return (0, 0, "", "", 0)
    T = transform(f)
    mm = 1000 * np.linalg.norm(T[:3, 3] - ref[:3, 3])
    d = ref[:3, :3].T @ T[:3, :3]
    s = np.linalg.norm(d - d.T, "fro") / np.sqrt(8)
    deg = np.degrees(np.arctan2(s, (np.trace(d) - 1.0) / 2))
    return (1, len(f[2]), float(mm), float(deg), int(mm <= 50 and deg <= 2))


def only_inliers(z, f):
    if f is None:
        return None
    r, t, ids = f
    x = z[ids]
    rr, tt = cv2.solvePnPRefineLM(
        x[:, :3].copy(), x[:, 3:5].copy(), K, None, r.copy(), t.copy()
    )
    return rr, tt, ids


def project(X, rt):
    p, jac = cv2.projectPoints(X, rt[:3], rt[3:], K, None)
    return p.reshape(-1, 2), jac[:, :6]


def cost(res):
    return float(np.log1p(np.einsum("ij,ij->i", res, res) * 0.25).sum())


def refit(m, f, history=None):
    """Three full Cauchy steps. Both pixel coordinates share one weight."""
    if f is None:
        return None
    r, t, ids = f
    X = m[:, :3].astype(float)
    target = m[:, 3:5].astype(float)
    rt = np.vstack((r, t))
    uv, J = project(X, rt)
    e = target - uv
    s = cost(e)
    if history is not None:
        history.append(s)
    for _ in range(3):
        w = 1.0 / (1.0 + 0.25 * np.einsum("ij,ij->i", e, e))
        A = J.T * np.repeat(w, 2)
        H = A @ J
        H.flat[::7] += 1e-6 * (1.0 + H.diagonal())
        step = np.linalg.solve(H, A @ e.reshape(-1, 1))
        if not np.isfinite(step).all():
            break
        trial = rt + step
        if np.any(X @ cv2.Rodrigues(trial[:3])[0][2] + trial[5, 0] <= 0):
            break
        v, j = project(X, trial)
        z = target - v
        after = cost(z)
        if not after < s:
            break
        rt, e, J, s = trial, z, j, after
        if history is not None:
            history.append(s)
    return rt[:3], rt[3:], ids


def sort_key(m):
    return np.lexsort((m[:, 3], m[:, 4], m[:, 5], m[:, 6]))


def key(m):
    return np.ascontiguousarray(m[:, 3:7]).view("V16").ravel()


def shared(a, b):
    ka, kb = key(a), key(b)
    if len(np.unique(ka)) != len(ka) or len(np.unique(kb)) != len(kb):
        raise ValueError("duplicate match")
    _, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    x, y = a[np.sort(ia)], b[np.sort(ib)]
    if not np.array_equal(x[sort_key(x)], y[sort_key(y)]):
        raise ValueError("identical pixels disagree on geometry")
    return x, y


def timed(fn, *args):
    t = perf_counter_ns()
    v = fn(*args)
    return v, (perf_counter_ns() - t) / 1000


def main(args):
    cv2.setNumThreads(1)
    counts = {}
    with (args.out / "control.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "scene",
                "lag",
                "first",
                "last",
                "turn",
                "mode",
                "variant",
                "depth",
                "common",
                "ok",
                "initial_inliers",
                "mm",
                "deg",
                "accept",
                "us",
            ]
        )
        for lag in (3, 1, 9):
            for ds in ("rpy",) if args.rpy else ("desk", "xyz"):
                with (args.root / ds / "pairs.csv").open() as fp:
                    rows = [p for p in csv.DictReader(fp) if int(p["lag"]) == lag]
                with np.load(args.out / f"{ds}-{lag}.npz", allow_pickle=False) as f:
                    pairs, gt, Z, idx = (f[k] for k in ("pairs", "gt", "match", "ix"))
                    counts[str(f["engine"])] = counts.get(str(f["engine"]), 0) + len(gt)
                assert len(rows) == len(pairs) == len(gt) == (len(idx) - 1) // 2
                for j, (p, ref) in enumerate(zip(rows, gt)):
                    i, k = map(int, pairs[j])
                    if (i, k) != (int(p["first"]), int(p["last"])):
                        raise AssertionError("pair order")
                    a, b, c = idx[2 * j : 2 * j + 3]
                    z = [Z[a:b], Z[b:c]]
                    same = shared(*z)
                    truth = []
                    for h, m in enumerate(z):
                        mode = MODES[h]
                        v = same[h]
                        core = [ds, lag, i, k, p["turn_deg"], mode]
                        base, tb = timed(pnp, m)
                        ok, n, mm, deg, accept = score(base, ref)
                        for u, val in [
                            ("ok", ok),
                            ("inliers", n),
                            ("accept", accept),
                            ("mm", mm),
                            ("deg", deg),
                        ]:
                            q = p[mode + "_" + u]
                            if q == val == "":
                                continue
                            if abs(float(q) - val) > 1e-7:
                                raise ValueError((core, u, q, val))
                        spatial = m[sort_key(m)]
                        sf, ts = timed(pnp, spatial)
                        lf, tl = timed(only_inliers, m, base)
                        rf, tr = timed(refit, m, base)
                        rs, trs = timed(refit, spatial, sf)
                        cf, tc = timed(pnp, v)
                        cc, tcc = timed(pnp, v[sort_key(v)])
                        truth.append(score(cc, ref))
                        for typ, f, t in (
                            ("base", base, tb),
                            ("spatial", sf, ts),
                            ("lm", lf, tl),
                            ("cauchy", rf, tr),
                            ("spatial_cauchy", rs, trs),
                            ("common", cf, tc),
                            ("ordered_common", cc, tcc),
                        ):
                            w.writerow(
                                [
                                    *core,
                                    typ,
                                    len(m),
                                    len(v),
                                    *score(f, ref),
                                    round(t, 3),
                                ]
                            )
                    if truth[0] != truth[1]:
                        raise AssertionError("negative control")
                stream.flush()
                print(ds, lag, len(rows), "ok", flush=True)
    print("AUDIT OK", counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument(
        "--rpy", action="store_true", help="Use only the separate rotation recording"
    )
    main(parser.parse_args())
