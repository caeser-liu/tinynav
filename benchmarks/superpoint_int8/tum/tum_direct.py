"""Check match geometry before RANSAC on every primary pair; stress fixed matches on switches or the fast-turn slice."""

import argparse
import asyncio
import csv
from pathlib import Path

import cv2
import numpy as np

from replay_pose import estimate_pose
from tinynav.core.models_trt import LightGlueTRT
from tum_data import K, SHAPE, refs, relative, SPEC
from tum_replay import MODES, stack, quality


def score_matches(p, q, depth, ref):
    # Sample the later depth at truncated integer pixels as in process_keypoints.
    u, v = q.astype(int).T
    if (u < 0).any() or (v < 0).any() or (u >= SHAPE[1]).any() or (v >= SHAPE[0]).any():
        raise ValueError("Bad current pixel")
    d = depth[v, u]
    keep = (d > 0.1) & (d < 10)
    rays = np.column_stack([q[keep], np.ones(keep.sum())]) @ np.linalg.inv(K).T
    prev = (rays * d[keep, None]) @ ref[:3, :3].T + ref[:3, 3]
    proj = prev @ K.T
    error = np.full(len(prev), np.inf)
    pos = proj[:, 2] > 0
    error[pos] = np.linalg.norm(proj[pos, :2] / proj[pos, 2:3] - p[keep][pos], axis=1)
    return [
        len(q),
        len(prev),
        int((error <= 2).sum()),
        int((error <= 3).sum()),
        float(np.median(error)),
    ]


def rerun(p, q, d, idx, ref, order):
    estimate_pose.cache_clear()
    cv2.setRNGSeed(17)
    ok, T, _, _, ids = estimate_pose(p[order], q[order], d, K, idx[order])
    return quality((ok, T, len(idx), len(ids)), ref)


def write(file, rows):
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


async def run(folder, plan, fast=False):
    cv2.setNumThreads(1)
    rgb, _, files, _, _, poses = refs(folder)
    data = [stack(folder, n, len(rgb)) for n in ("raw", "opt")]
    glue = LightGlueTRT(str(plan))
    summaries = []
    orders = []
    with (folder / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    for pair in rows:
        if int(pair["lag"]) != SPEC["lags"][0]:
            continue
        i, j = int(pair["first"]), int(pair["last"])
        depth = (
            cv2.imread(str(folder / files[j]), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / 5000.0
        )
        ref = relative(poses[i], poses[j])
        row = {"first": i, "last": j}
        change = pair["fp16_accept"] != pair["int8_accept"]
        for name, features in zip(MODES, data):
            a, b = features[i], features[j]
            glue.infer.cache_clear()
            out = await glue.infer(
                a["kpts"],
                b["kpts"],
                a["descps"],
                b["descps"],
                a["mask"],
                b["mask"],
                SHAPE,
                SHAPE,
            )
            m = out["match_indices"][0]
            ids = np.flatnonzero(m != -1)
            if len(ids) != int(pair[name + "_matches"]):
                raise ValueError("Non-reproducible match count")
            p = a["kpts"][0, ids]
            q = b["kpts"][0, m[ids]]
            for key, v in zip(
                ["matches", "depth", "px2", "px3", "median_px"],
                score_matches(p, q, depth, ref),
            ):
                row[name + "_" + key] = v
            if float(pair["turn_deg"]) >= SPEC["fast_turn_deg"] if fast else change:
                prev = rerun(p, q, depth, ids, ref, np.arange(len(q)))
                for key in ["inliers", "mm", "deg", "accept"]:
                    np.testing.assert_allclose(
                        prev[key], float(pair[name + "_" + key]), atol=1e-8
                    )
                for seed in range(128):
                    perm = np.random.default_rng(17800 + seed).permutation(len(q))
                    ans = rerun(p, q, depth, ids, ref, perm)
                    orders.append(
                        dict(first=i, last=j, mode=name, seed=17800 + seed, **ans)
                    )
        summaries.append(row)
    if not fast:
        write(folder / "geometry.csv", summaries)
    if orders:
        write(folder / ("turns.csv" if fast else "shuffled.csv"), orders)
    print("pairs", len(summaries), "shuffled", len(orders))
    for name in MODES:
        print(
            name,
            [
                sum(x[name + "_" + k] for x in summaries)
                for k in ["matches", "depth", "px2", "px3"]
            ],
        )
    print("complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.folder, args.plan, args.fast))
