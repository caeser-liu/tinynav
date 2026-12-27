"""Paired, open-loop RGB-D relative motion checks. No trajectory alignment or scale fit."""

import argparse
import asyncio
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from replay_pose import estimate_pose
from tinynav.core.models_trt import LightGlueTRT
from tum_data import SHAPE, K, NETWORK, SPEC, refs, relative, digest

MODES = ["fp16", "int8"]


def stack(folder, name, total):
    path = folder / (name + "-320x424.npz")
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in ("kpts", "scores", "descps", "mask")}
    expected = {
        "mask": (total, 512),
        "scores": (total, 512),
        "kpts": (total, 512, 2),
        "descps": (total, 512, 256),
    }
    for k, v in a.items():
        if v.shape != expected[k] or not np.isfinite(v).all():
            raise ValueError((k, v.shape))
    p = a["kpts"][a["mask"]]
    if not ((p >= 0) & (p < np.array(NETWORK[::-1]))).all():
        raise ValueError("Point out of bounds")
    a["kpts"] = (a["kpts"] + 0.5) * np.array(
        [SHAPE[1] / NETWORK[1], SHAPE[0] / NETWORK[0]], np.float32
    ) - 0.5
    a["mask"] = a["mask"][..., None]
    print(path.name, digest(path), int(a["mask"].sum()), flush=True)
    return [{k: v[i : i + 1] for k, v in a.items()} for i in range(total)]


def degrees(r):
    return float(np.degrees(Rotation.from_matrix(r).magnitude()))


async def solve(glue, prev, curr, depth):
    glue.infer.cache_clear()
    m = await glue.infer(
        prev["kpts"],
        curr["kpts"],
        prev["descps"],
        curr["descps"],
        prev["mask"],
        curr["mask"],
        SHAPE,
        SHAPE,
    )
    if glue.infer.cache_info().misses != 1:
        raise RuntimeError("Unexpected match cache hit")
    mapping = m["match_indices"][0]
    a = np.flatnonzero(mapping != -1)
    b = mapping[a]
    if np.any(b < 0) or np.any(b >= 512):
        raise ValueError("Bad match index")
    estimate_pose.cache_clear()
    cv2.setRNGSeed(17)
    ok, T, _, _, indices = estimate_pose(
        prev["kpts"][0, a], curr["kpts"][0, b], depth, K, a
    )
    if estimate_pose.cache_info().misses != 1:
        raise RuntimeError("Unexpected PnP cache hit")
    if ok and (not np.isfinite(T).all() or abs(np.linalg.det(T[:3, :3]) - 1) > 1e-6):
        raise ValueError("Bad transform")
    return ok, T, len(a), len(indices)


def quality(result, ref):
    ok, T, n, m = result
    out = {"ok": int(ok), "matches": n, "inliers": m, "mm": "", "deg": "", "accept": 0}
    if ok:
        delta = relative(ref, T)
        t = float(np.linalg.norm(delta[:3, 3]))
        r = degrees(delta[:3, :3])
        out.update(
            mm=1000 * t,
            deg=r,
            accept=int(
                t <= SPEC["translation_limit_m"] and r <= SPEC["rotation_limit_deg"]
            ),
        )
    return out


async def replay(folder, plan, output, reverse):
    cv2.setNumThreads(1)
    rgb, _, depthfiles, delta, valid, poses = refs(folder)
    data = [stack(folder, n, len(rgb)) for n in ("raw", "opt")]
    n = 0
    glue = LightGlueTRT(str(plan))
    rows = []
    for j in range(1, len(rgb)):
        if not valid[j] or abs(delta[j]) > SPEC["depth_max_s"]:
            continue
        raw = cv2.imread(str(folder / depthfiles[j]), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape != SHAPE or raw.dtype != np.uint16:
            raise ValueError("Depth format changed")
        depth = raw.astype(np.float32) / 5000.0
        for lag in SPEC["lags"]:
            i = j - lag
            if i < 0 or not valid[i]:
                continue
            gt = relative(poses[i], poses[j])
            row = dict(
                lag=lag,
                first=i,
                last=j,
                start_s="%.6f" % rgb[i],
                end_s="%.6f" % rgb[j],
                gap_ms=1000 * (rgb[j] - rgb[i]),
                depth_ms=delta[j] * 1000,
                motion_mm=1000 * np.linalg.norm(gt[:3, 3]),
                turn_deg=degrees(gt[:3, :3]),
            )
            modes = [0, 1] if (n + reverse) % 2 == 0 else [1, 0]
            results = {}
            for mode in modes:
                results[mode] = await solve(glue, data[mode][i], data[mode][j], depth)
            for mode, name in enumerate(MODES):
                row.update(
                    {name + "_" + k: v for k, v in quality(results[mode], gt).items()}
                )
            rows.append(row)
            n += 1
    counts = json.loads((folder / "input.json").read_text())["counts"]
    for k in SPEC["lags"]:
        if sum(r["lag"] == k for r in rows) != counts[str(k)]["eligible"]:
            raise ValueError("Missing synchronized pairs")
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(output.name, len(rows), digest(output), flush=True)
    for k in SPEC["lags"]:
        selected = [r for r in rows if r["lag"] == k]
        for mode in MODES:
            summary = [
                sum(r[mode + "_" + key] for r in selected)
                for key in ("ok", "accept", "inliers")
            ]
            errors = [
                [r[mode + "_" + key] for key in ("mm", "deg")]
                for r in selected
                if r[mode + "_ok"]
            ]
            print(
                k,
                mode,
                len(selected),
                summary,
                np.percentile(errors, [50, 95], axis=0).round(4).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reverse", action="store_true")
    opt = p.parse_args()
    asyncio.run(replay(opt.folder, opt.plan, opt.output, opt.reverse))
