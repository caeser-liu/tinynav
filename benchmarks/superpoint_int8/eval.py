import asyncio
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tinynav.core.models_trt import LightGlueTRT, SuperPointTRT

from glue import match, view
from metrics import agreement, stereo, summary

cv2.setNumThreads(1)
ROOT = Path(os.environ["OROOT"])
PLAN = ROOT / "plans"
H, W = 320, 424


def checkouts(out, scale):
    v = out["mask"]
    k = out["kpts"]
    if not (
        v.shape == (1, 512, 1)
        and k.shape == (1, 512, 2)
        and out["scores"].shape == (1, 512)
        and out["descps"].shape == (1, 512, 256)
    ):
        raise ValueError("shape")
    assert [out[k].dtype for k in ("kpts", "scores", "descps", "mask")] == [
        np.float32,
        np.float32,
        np.float16,
        np.bool_,
    ]
    assert all(np.isfinite(x).all() for x in out.values())
    xy = k[v[:, :, 0]]
    if len(xy):
        assert np.all((xy >= 0) & (xy < np.array(scale)[::-1]))
        mag = np.linalg.norm(out["descps"][v[:, :, 0]].astype(np.float32), axis=-1)
        return [
            int(np.sum(np.abs(mag - 1) > 0.01)),
            int(np.sum(mag == 0)),
            float(mag.min()),
            float(mag.max()),
        ]
    return [0, 0, 1.0, 1.0]


def map_result(d, h, w):
    d["mask"] = d["mask"].reshape(1, 512, 1)
    d["kpts"] = (d["kpts"] + 0.5) * np.array([w / W, h / H], np.float32) - 0.5
    return d


async def evaluate(folder, names, split="test"):
    assert len(names) == 2 and names[0] != names[1]
    files = sorted((ROOT / "data" / split).glob("*_left.png"))
    frames = []
    for i, path in enumerate(files):
        a = cv2.imread(str(path), 0)
        b = cv2.imread(str(path).replace("left.png", "right.png"), 0)
        c, M = view(a, i)
        frames.append((a, b, c, M))
    assert len(frames) == {"dev": 64, "test": 160}[split]
    lg = LightGlueTRT(str(PLAN / "lg.plan"))
    refs = []
    report = {}
    for name in names:
        if folder.name == "native":
            model = SuperPointTRT(str(PLAN / (name + ".plan")))

            async def infer(i, x):
                return await model.infer(x)
        else:
            with np.load(folder / (name + "-320x424.npz"), allow_pickle=False) as f:
                cache = dict(f)
            assert len(cache["mask"]) == 3 * len(files)

            async def infer(i, x):
                return map_result({k: v[i : i + 1] for k, v in cache.items()}, *x.shape)

        rows = []
        for i, (a, b, c, M) in enumerate(frames):
            l, r, g = [await infer(i * 3 + j, image) for j, image in enumerate((a, b, c))]
            normchecks = [checkouts(item, a.shape) for item in (l, r, g)]
            if name == names[0]:
                refs.append((l, r, g))
            agree = np.stack([agreement(x, y, rad=3.0) for x, y in zip(refs[i], (l, r, g))])
            s = await match(lg, l, r, a.shape)
            w = await match(lg, l, g, a.shape, M)
            rows.append(
                dict(
                    pair=i,
                    norm=normchecks,
                    agreement=agree.tolist(),
                    stereo=s.tolist(),
                    warp=w.tolist(),
                    mnn=stereo(l, r, 3).tolist(),
                    valid=[int(x["mask"].sum()) for x in (l, r, g)],
                )
            )
        report[name] = rows
        norms = np.array([r["norm"] for r in rows]).reshape(-1, 4)
        print(
            name,
            "norm outliers,zeros,min,max",
            norms[:, :2].sum(0),
            norms[:, 2].min(),
            norms[:, 3].max(),
            flush=True,
        )
        stats = summary(np.sum([np.asarray(r["agreement"]) for r in rows], axis=(0, 1)))
        print(
            name,
            "pairs",
            len(rows),
            "counts",
            np.sum([r["valid"] for r in rows], axis=0),
            "all",
            sum(sum(r["valid"]) for r in rows),
            "metrics",
            [(k, round(v, 5)) for k, v in stats.items()],
            flush=True,
        )
        for key in ("stereo", "warp", "mnn"):
            rec = np.sum([r[key] for r in rows], axis=0)
            pct = rec[2] / rec[1] if len(rec) > 2 else rec[1] / rec[0]
            print(key, rec, "precision", round(pct, 6), flush=True)
        (ROOT / f"results-{folder.name}-{split}.json").write_text(json.dumps(report))
    ref, cur = list(report.values())[:2]
    assert len(ref) == len(cur)
    st = summary(np.sum([np.asarray(r["agreement"]) for r in cur], axis=(0, 1)))
    gates = {"counts": 0.95 <= st["count"] <= 1.05, "cosine": st["cos"] >= 0.99}
    for key, threshold in [("stereo", 0.01), ("warp", 0.015)]:
        s, t = [np.sum([r[key] for r in rows], axis=0) for rows in [ref, cur]]
        gates[key + "_precision"] = t[2] / t[1] >= s[2] / s[1] - threshold
        gates[key + "_inliers"] = t[2] >= 0.95 * s[2]
    print("pass", gates, flush=True)
    if not all(gates.values()):
        raise ValueError("failed gates")


if __name__ == "__main__":
    asyncio.run(evaluate(ROOT / sys.argv[1], sys.argv[2:], os.environ.get("SPLIT", "test")))
