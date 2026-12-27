import cv2
import numpy as np


def visible(out):
    p, s, d, m = (out[k] for k in ["kpts", "scores", "descps", "mask"]) if isinstance(out, dict) else out
    assert m.dtype == np.bool_
    p = p.reshape(-1, 2).astype(np.float32)
    s = s.reshape(-1).astype(np.float32)
    d = d.reshape(-1, 256).astype(np.float32)
    m = m.reshape(-1)
    if not (np.isfinite(p[m]).all() and np.isfinite(d[m]).all() and np.isfinite(s[m]).all()):
        raise ValueError("non-finite")
    return p[m], s[m], d[m] / np.maximum(np.linalg.norm(d[m], axis=-1, keepdims=True), 1e-10)


def mutual(a, b):
    if min(len(a), len(b)) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    sim = a @ b.T
    j = sim.argmax(1)
    i = np.flatnonzero(sim.argmax(0)[j] == np.arange(len(a)))
    return i, j[i]


def agreement(a, b, rad=2):
    p, s, d = visible(a)
    q, t, e = visible(b)
    if len(p) * len(q) == 0:
        return np.array([len(p), len(q), 0, 0, 0, 0, 0.0])
    dist = cv2.batchDistance(p, q, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)[1][:, 0]
    back = cv2.batchDistance(q, p, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)[1][:, 0]
    shift = ((p - q[dist]) ** 2).sum(-1)
    i = np.flatnonzero((shift <= rad**2) & (back[dist] == np.arange(len(p))))
    j = dist[i]
    return np.array(
        [
            len(p),
            len(q),
            len(i),
            (shift[i] == 0).sum(),
            (d[i] * e[j]).sum(),
            np.abs(s[i] - t[j]).sum(),
            np.sum(s[i]),
        ]
    )


def stereo(l, r, delta=2):
    p, _, d = visible(l)
    q, _, e = visible(r)
    i, j = mutual(d, e)
    xy = p[i] - q[j]
    good = (np.abs(xy[:, 1]) <= delta) & (xy[:, 0] >= 0)
    return np.array([len(i), good.sum()])


def summary(arr):
    a, b, n, eq, cs, diff, s = arr
    return dict(
        count=b / max(a, 1),
        recall=n / max(a, 1),
        precision=n / max(b, 1),
        same=eq / max(a, 1),
        cos=cs / max(n, 1),
        score_err=diff / max(s, 1e-9),
    )
