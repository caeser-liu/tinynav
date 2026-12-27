"""Replay the original TensorRT matcher once. Keep correspondences locally only."""

import os
import asyncio
import csv
import argparse
import subprocess
from pathlib import Path
import numpy as np
import cv2
from replay_pose import process_keypoints
from tinynav.core.models_trt import LightGlueTRT
from tum_data import K, SHAPE, refs, relative, digest
from tum_replay import MODES, stack
from tum_direct import rerun


def check_idle():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    if any(x.strip() != str(os.getpid()) for x in out.splitlines() if x.strip()):
        raise SystemExit("paused, another GPU process is active")


async def collect(args):
    cv2.setNumThreads(1)
    check_idle()
    print("engine", digest(args.plan), flush=True)
    glue = LightGlueTRT(str(args.plan))
    for name in ("rpy",) if args.rpy else ("desk", "xyz"):
        ds = args.root / name
        rgb, _, files, _, _, poses = refs(ds)
        with (ds / "pairs.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        data = [stack(ds, n, len(rgb)) for n in ("raw", "opt")]
        for lag in (3, 1, 9):
            target = args.out / f"{name}-{lag}.npz"
            if target.is_file():
                print("cached", target.name, flush=True)
                continue
            z = []
            ix = [0]
            gt = []
            pairs = []
            for pair in rows:
                if int(pair["lag"]) != lag:
                    continue
                if len(gt) % 64 == 0:
                    check_idle()
                i, j = int(pair["first"]), int(pair["last"])
                d = (
                    cv2.imread(str(ds / files[j]), cv2.IMREAD_UNCHANGED).astype(
                        np.float32
                    )
                    / 5000.0
                )
                ref = relative(poses[i], poses[j])
                gt.append(ref)
                pairs.append([i, j])
                for mode, fs in zip(MODES, data):
                    a, b = fs[i], fs[j]
                    glue.infer.cache_clear()
                    result = await glue.infer(
                        a["kpts"],
                        b["kpts"],
                        a["descps"],
                        b["descps"],
                        a["mask"],
                        b["mask"],
                        SHAPE,
                        SHAPE,
                    )
                    assert glue.infer.cache_info().misses == 1
                    m = result["match_indices"][0]
                    ids = np.flatnonzero(m != -1)
                    p = a["kpts"][0, ids]
                    q = b["kpts"][0, m[ids]]
                    orig = rerun(p, q, d, ids, ref, np.arange(len(ids)))
                    for key in ("ok", "matches", "inliers", "accept", "mm", "deg"):
                        v = pair[mode + "_" + key]
                        if v == orig[key] == "":
                            continue
                        if not np.isclose(float(v), orig[key], rtol=0, atol=1e-7):
                            raise ValueError((name, lag, i, j, mode, key, v, orig[key]))
                    X, Y, u = process_keypoints(
                        p.astype(np.float32),
                        q.astype(np.float32),
                        np.arange(len(ids), dtype=np.int32),
                        d,
                        K.astype(np.float32),
                    )
                    z.append(np.column_stack((X, Y, q[u])).astype(np.float32))
                    ix.append(ix[-1] + len(u))
                if len(gt) % 210 == 0:
                    print(name, lag, len(gt), flush=True)
            print(
                "matched baseline",
                name,
                lag,
                len(gt) * 2,
                "depth observations",
                ix[-1],
                flush=True,
            )
            tmp = target.with_suffix(".part.npz")
            np.savez(
                tmp,
                match=np.concatenate(z),
                ix=ix,
                gt=gt,
                pairs=pairs,
                engine=digest(args.plan),
            )
            tmp.replace(target)
    print("CACHE OK", flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    for key in ("root", "plan", "out"):
        pa.add_argument(key, type=Path)
    pa.add_argument(
        "--rpy", action="store_true", help="Use only the separate rotation recording"
    )
    cfg = pa.parse_args()
    cfg.out.mkdir(exist_ok=True, parents=True)
    asyncio.run(collect(cfg))
