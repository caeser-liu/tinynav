"""Prepare the two RGB-D sequences and compute the synchronized relative pose reference."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import tarfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SPEC = json.loads(Path(__file__).with_name("protocol.json").read_text())
FX, FY, CX, CY = SPEC["camera"]
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)
NETWORK = (320, 424)
SHAPE = (480, 640)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(source, folder, seq):
    folder.mkdir(exist_ok=True, parents=True)
    prefix = "rgbd_dataset_freiburg1_" + seq + "/"
    seen = set()
    size = 0
    with tarfile.open(source, "r|gz") as archive:
        for item in archive:
            if not item.name.startswith(prefix) or not item.isfile():
                continue
            path = item.name[len(prefix) :]
            if not re.fullmatch(
                r"(?:rgb|depth|groundtruth)\.txt|(?:rgb|depth)/[0-9]+\.[0-9]+\.png",
                path,
            ):
                continue
            size += item.size
            if item.size > 4_000_000 or size > 2_000_000_000 or path in seen:
                raise RuntimeError("Unexpected archive member")
            seen.add(path)
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                raise RuntimeError("Unexpected file")
            with archive.extractfile(item) as fp:
                target.write_bytes(fp.read())
    if not {"rgb.txt", "depth.txt", "groundtruth.txt"} <= seen:
        raise ValueError("TUM archive incomplete")


def entries(folder, kind):
    values = np.loadtxt(folder / (kind + ".txt"), dtype=str, ndmin=2)
    times = values[:, 0].astype(float)
    if not np.all(np.diff(times) > 0) or not np.isfinite(times).all():
        raise ValueError("Frame timestamps invalid")
    if values.shape[1] != 2 or not all(
        re.fullmatch(kind + r"/[0-9]+\.[0-9]+\.png", p) for p in values[:, 1]
    ):
        raise ValueError("Invalid paths")
    return times, values[:, 1]


def synchronize(rgb, depths, gt):
    if (
        not np.all(np.diff(gt[:, 0]) > 0)
        or gt.shape[1] != 8
        or not np.isfinite(gt).all()
    ):
        raise ValueError("Ground truth invalid")
    if np.any(np.abs(np.linalg.norm(gt[:, 4:8], axis=1) - 1) > 1e-3):
        raise ValueError("Invalid orientation")
    upper = np.clip(np.searchsorted(depths, rgb), 1, len(depths) - 1)
    di = np.where(
        np.abs(depths[upper] - rgb) < np.abs(depths[upper - 1] - rgb), upper, upper - 1
    )
    delta = depths[di] - rgb
    ts = gt[:, 0]
    hi = np.clip(np.searchsorted(ts, rgb), 1, len(ts) - 1)
    ok = (
        (ts[0] <= rgb)
        & (rgb <= ts[-1])
        & ((ts[hi] - ts[hi - 1]) <= SPEC["gt_max_bracket_s"])
    )
    t = np.clip(rgb, ts[0], ts[-1])
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, :3] = Slerp(ts - ts[0], Rotation.from_quat(gt[:, 4:8]))(
        t - ts[0]
    ).as_matrix()
    poses[:, :3, 3] = np.column_stack([np.interp(t, ts, x) for x in gt[:, 1:4].T])
    poses[~ok] = np.nan
    return di, delta, ok, poses


def relative(a, b):
    out = np.eye(4)
    out[:3, :3] = a[:3, :3].T @ b[:3, :3]
    out[:3, 3] = a[:3, :3].T @ (b[:3, 3] - a[:3, 3])
    return out


def refs(folder):
    rgb, color = entries(folder, "rgb")
    dt, file = entries(folder, "depth")
    gt = np.loadtxt(folder / "groundtruth.txt")
    di, delta, ok, poses = synchronize(rgb, dt, gt)
    return rgb, color, file[di], delta, ok, poses


def prepare(source, folder, seq):
    cv2.setNumThreads(1)
    unpack(source, folder, seq)
    rgb, color, depth, delta, ok, _ = refs(folder)
    frames = np.empty((len(color), *NETWORK), dtype=np.uint8)
    for i, f in enumerate(color):
        img = cv2.imread(str(folder / f), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != SHAPE:
            raise ValueError(f)
        frames[i] = cv2.resize(img, NETWORK[::-1], interpolation=cv2.INTER_LINEAR)
    out = folder / ("kc-" + seq + ".npz")
    np.savez(out, main=frames)
    counts = {}
    for k in SPEC["lags"]:
        both = ok[:-k] & ok[k:]
        keep = both & (np.abs(delta[k:]) <= SPEC["depth_max_s"])
        counts[str(k)] = dict(
            total=len(keep),
            missing_pose=int((~both).sum()),
            missing_depth=int((both & ~keep).sum()),
            eligible=int(keep.sum()),
        )
    details = dict(
        recording=seq,
        archive_sha256=digest(source),
        input_tensor_sha256=hashlib.sha256(frames).hexdigest(),
        frames=len(frames),
        counts=counts,
    )
    (folder / "input.json").write_text(json.dumps(details, indent=2) + "\n")
    print(details, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sequence", choices=SPEC["recordings"])
    ap.add_argument("archive", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    prepare(args.archive, args.out_dir, args.sequence)
