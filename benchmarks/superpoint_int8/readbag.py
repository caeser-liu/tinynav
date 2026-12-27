"""Read only the synchronized IR image streams in the reference rosbag."""

import argparse
import collections
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import cv2
import numpy as np


def stamp(b):
    if b[:4] != b"\0\1\0\0":
        raise ValueError("Expected little-endian CDR")
    sec, ns = struct.unpack_from("<iI", b, 4)
    return sec * 10**9 + ns


def decode(b):
    stamp(b)
    end = 16 + struct.unpack_from("<I", b, 12)[0]
    offset = (end + 3) & ~3
    height, width, n = struct.unpack_from("<3I", b, offset)
    offset += 12
    enc = b[offset : offset + n - 1]
    if enc not in (b"mono8", b"8UC1") or not (0 < height <= 2048 and 0 < width <= 4096):
        raise ValueError((height, width, enc))
    offset = (offset + n + 1 + 3) & ~3
    stride, size = struct.unpack_from("<II", b, offset)
    offset += 8
    if stride < width or stride * height != size or not size <= len(b) - offset <= size + 3:
        raise ValueError((height, width, stride, size, len(b) - offset))
    return np.frombuffer(b, np.uint8, size, offset).reshape(height, stride)[:, :width]


def pairs(db):
    def stream(camera):
        topic = f"/camera/camera/infra{camera}/image_rect_raw"
        (tid,) = db.execute(
            "SELECT id FROM topics WHERE name=? AND type=? AND serialization_format='cdr'",
            (topic, "sensor_msgs/msg/Image"),
        ).fetchone()
        rows = db.execute("SELECT id,substr(data,1,12) FROM messages WHERE topic_id=?", (tid,))
        return sorted((stamp(header), i) for i, header in rows)

    left, right = stream(1), stream(2)
    stamps = [t for t, _ in right]
    loc = np.searchsorted(stamps, [t for t, _ in left])
    out = []
    last = -1
    for (t, li), j in zip(left, loc):
        k = min((v for v in (j - 1, j) if 0 <= v < len(right)), key=lambda v: abs(right[v][0] - t))
        if k > last and abs(t - right[k][0]) < 2_000_000:
            out.append((li, right[k][1], t, right[k][0] - t))
            last = k
    print(
        "streams",
        len(left),
        len(right),
        "paired",
        len(out),
        "offset ns",
        collections.Counter(p[3] for p in out).most_common(4),
    )
    if len(out) != 3866 or any(p[3] for p in out):
        raise ValueError("Unexpected reference sequence")
    return out


def export(src, out):
    with sqlite3.connect(src.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        pairs_ = pairs(db)
        manifest = {}
        for split, lo, hi, num in (
            ("cal", 0.01, 0.29, 96),
            ("dev", 0.34, 0.59, 64),
            ("test", 0.66, 0.99, 160),
        ):
            records = []
            (out / split).mkdir(exist_ok=True, parents=True)
            for i, idx in enumerate(
                np.linspace(int(len(pairs_) * lo), int(len(pairs_) * hi), num, dtype=int)
            ):
                li, ri, t, delta = pairs_[idx]
                r = {"pair": int(idx), "t": t, "delta": delta, "left": li, "right": ri}
                for side, mid in [("left", li), ("right", ri)][: 1 if split == "cal" else 2]:
                    image = decode(db.execute("SELECT data FROM messages WHERE id=?", (mid,)).fetchone()[0])
                    if image.shape != (480, 848):
                        raise ValueError(image.shape)
                    r[side + "_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
                    path = out / split / f"{i:04d}_{side}.png"
                    if not cv2.imwrite(str(path), image):
                        raise OSError(str(path))
                records.append(r)
            manifest[split] = records
            print(
                split,
                len(records),
                records[0]["pair"],
                records[-1]["pair"],
                len(set(r["left_sha256"] for r in records)),
                flush=True,
            )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    export(args.bag, args.out)
