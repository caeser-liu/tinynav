"""Post-hoc order sensitivity check on the three largest angular disagreements."""

import asyncio
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

from motion import (
    ROOT,
    SHAPE,
    LightGlueTRT,
    RetinifyTRT,
    image,
    features,
    estimate_pose,
    read_sensors,
    angle,
    integrated,
)
import json


def solve(p, q, depth, K, idx):
    cv2.setRNGSeed(17)
    estimate_pose.cache_clear()
    ok, T, _, _, keep = estimate_pose(p, q, depth, K, idx)
    return bool(ok), T, len(keep)


async def main(bag, table, out):
    cv2.setNumThreads(1)
    K, B, t, w = read_sensors(bag)
    records = json.loads((ROOT / "data" / "manifest.json").read_text())["test"]
    cases = np.genfromtxt(table, names=True, dtype=float, delimiter=",")
    finite = cases[np.isfinite(cases["between_deg"])]
    hardest = list(map(int, finite["step"][np.argsort(finite["between_deg"])[-3:]]))
    if not hardest:
        raise ValueError("No valid paired poses")
    folder = ROOT / "data" / "test"
    stacks = [features(k, len(records)) for k in ("raw", "opt")]
    glue = LightGlueTRT(str(ROOT / "plans" / "lg.plan"))
    stereo = RetinifyTRT(str(ROOT / "plans" / "retinify.plan"))
    rows = []
    for i in sorted(hardest):
        a, b = records[i - 1 : i + 1]
        left, right = [image(folder, i, side, b) for side in ("left", "right")]
        gyro = integrated(t, w, a["t"], b["t"])
        _, depth = await stereo.infer(
            left, right, np.array([[B]]), np.array([[K[0, 0]]])
        )
        for name, stack in zip(("fp16", "int8"), stacks):
            prev, curr = stack[i - 1 : i + 1]
            glue.infer.cache_clear()
            result = await glue.infer(
                prev["kpts"],
                curr["kpts"],
                prev["descps"],
                curr["descps"],
                prev["mask"],
                curr["mask"],
                SHAPE,
                SHAPE,
            )
            m = result["match_indices"][0]
            idx = np.flatnonzero(m != -1)
            p = prev["kpts"][0, idx]
            q = curr["kpts"][0, m[idx]]
            success, base, count = solve(p, q, depth, K, idx)
            ref = cases[i - 1]
            if (
                not success
                or count != ref[name + "_inliers"]
                or abs(angle(gyro.T @ base[:3, :3]) - ref[name + "_gyro_gap_deg"])
                > 1e-5
            ):
                raise RuntimeError(
                    "The unmodified point order must reproduce the input row"
                )
            for seed in range(1, 65):
                order = np.random.default_rng(seed).permutation(len(idx))
                ok, T, n = solve(p[order], q[order], depth, K, idx[order])
                rows.append(
                    dict(
                        step=i,
                        model=name,
                        seed=seed,
                        ok=int(ok),
                        inliers=n,
                        to_original_deg=f"{angle(base[:3, :3].T @ T[:3, :3]):.8f}"
                        if ok
                        else "",
                        to_gyro_deg=f"{angle(gyro.T @ T[:3, :3]):.8f}" if ok else "",
                    )
                )
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    asyncio.run(main(*map(Path, sys.argv[1:])))
