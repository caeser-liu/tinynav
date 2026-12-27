"""Replay TinyNav's camera-motion front end on already-extracted features."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from motion_sensors import angle, integrated, read_sensors
from replay_pose import estimate_pose
from tinynav.core.models_trt import LightGlueTRT, RetinifyTRT, SuperPointTRT

ROOT = Path(os.environ["OROOT"])
SHAPE = (480, 848)


def image(folder, idx, side, record):
    a = cv2.imread(str(folder / f"{idx:04d}_{side}.png"), cv2.IMREAD_GRAYSCALE)
    if (
        a is None
        or a.shape != SHAPE
        or hashlib.sha256(a.tobytes()).hexdigest() != record[side + "_sha256"]
    ):
        raise ValueError(f"Wrong {side} image for pair {idx}")
    return a


def features(name, count):
    # The board runner stores [left, right, warped-left] for each pair.
    with np.load(ROOT / "jetson" / (name + "-320x424.npz"), allow_pickle=False) as data:
        x = {k: v[::3].copy() for k, v in data.items()}
    if len(x["mask"]) != count:
        raise ValueError("Unexpected Orin frame count")
    x["mask"] = x["mask"].reshape(count, 512, 1)
    x["kpts"] = (x["kpts"] + 0.5) * np.array([848 / 424, 480 / 320], np.float32) - 0.5
    if x["kpts"].shape != (count, 512, 2) or x["descps"].shape != (count, 512, 256):
        raise ValueError("Invalid feature tensors")
    return [{k: v[i : i + 1] for k, v in x.items()} for i in range(count)]


async def motion(glue, prev, curr, depth, K):
    # Keep the mapping, orientation and depth convention in perception_node.py.
    glue.infer.cache_clear()
    out = await glue.infer(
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
        raise RuntimeError("Expected an uncached LightGlue call")
    m = out["match_indices"][0]
    idx = np.flatnonzero(m != -1)
    if np.any((m[idx] < 0) | (m[idx] >= 512)):
        raise ValueError("Bad match index")
    p = prev["kpts"][0, idx]
    q = curr["kpts"][0, m[idx]]
    cv2.setRNGSeed(17)
    estimate_pose.cache_clear()
    ok, T, _, _, ids = estimate_pose(p, q, depth, K, idx)
    if estimate_pose.cache_info().misses != 1:
        raise RuntimeError("Expected an uncached PnP call")
    if ok and (not np.isfinite(T).all() or abs(np.linalg.det(T[:3, :3]) - 1) > 1e-5):
        raise ValueError("Invalid pose")
    return bool(ok), T, len(idx), len(ids)


def stats(name, result, reference):
    ok, T, n, m = result
    R = T[:3, :3]
    values = [
        int(ok),
        n,
        m,
        angle(R) if ok else "",
        angle(reference.T @ R) if ok else "",
        abs(angle(reference) - angle(R)) if ok else "",
        angle(reference @ R) if ok else "",
    ]
    keys = [
        "ok",
        "matches",
        "inliers",
        "turn_deg",
        "gyro_gap_deg",
        "magnitude_gap_deg",
        "inverse_gap_deg",
    ]
    return {name + "_" + k: v for k, v in zip(keys, values)}


async def replay(bag, split, output):
    cv2.setNumThreads(1)
    K, B, t, w = read_sensors(bag)
    records = json.loads((ROOT / "data" / "manifest.json").read_text())[split]
    folder = ROOT / "data" / split
    if split == "test":
        stacks = [features(k, len(records)) for k in ("raw", "opt")]
    else:
        stacks = []
        for name in ("reference", "public"):
            model = SuperPointTRT(str(ROOT / "plans" / (name + ".plan")))
            stacks.append(
                [
                    await model.infer(image(folder, i, "left", r))
                    for i, r in enumerate(records)
                ]
            )
    glue = LightGlueTRT(str(ROOT / "plans" / "lg.plan"))
    stereo = RetinifyTRT(str(ROOT / "plans" / "retinify.plan"))
    rows = []
    for i in range(1, len(records)):
        a, b = records[i - 1 : i + 1]
        left, right = [image(folder, i, side, b) for side in ("left", "right")]
        gyro = integrated(t, w, a["t"], b["t"])
        _, depth = await stereo.infer(
            left, right, np.array([[B]]), np.array([[K[0, 0]]])
        )
        if depth.shape != SHAPE or not (
            np.count_nonzero((depth > 0.1) & (depth < 10.0)) > 0
        ):
            raise ValueError("No valid reference depths")
        row = {
            "step": i,
            "first": a["pair"],
            "last": b["pair"],
            "elapsed_ms": (b["t"] - a["t"]) * 1e-6,
            "gyro_turn_deg": angle(gyro),
        }
        result = []
        for name, stack in zip(("fp16", "int8"), stacks):
            value = await motion(glue, stack[i - 1], stack[i], depth, K)
            result.append(value)
            row.update(stats(name, value, gyro))
        if result[0][0] and result[1][0]:
            r0, r1 = [r[1] for r in result]
            row["between_deg"] = angle(r0[:3, :3].T @ r1[:3, :3])
            row["between_mm"] = 1000 * np.linalg.norm(r0[:3, 3] - r1[:3, 3])
        else:
            row.update(between_deg="", between_mm="")
        rows.append(row)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (f"{v:.8f}" if isinstance(v, (float, np.floating)) else v)
                    for k, v in row.items()
                }
            )
    print("Replayed", len(rows), split, "steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bag", type=Path)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    asyncio.run(replay(args.bag, args.split, args.output))
