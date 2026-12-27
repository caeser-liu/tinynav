"""Known view transforms and 3 px geometric checks on valid LightGlue matches."""

import cv2
import numpy as np


def view(l, i):
    h, w = l.shape
    a = 1 if i % 2 == 0 else -1
    M = np.eye(3)
    M[:2, :] = cv2.getRotationMatrix2D((w / 2, h / 2), a * (6 + i % 8), 0.93 + 0.04 * (i % 4))
    M[:2, 2] += [a * 20, -a * 13]
    M[2, :2] = np.array([4e-5, -5e-5]) * a
    out = cv2.warpPerspective(l, M, (w, h))
    return cv2.convertScaleAbs(out, alpha=0.91 + 0.12 * (i % 3), beta=3), M


async def match(lg, left, right, shape, M=None):
    out = await lg.infer(
        left["kpts"],
        right["kpts"],
        left["descps"],
        right["descps"],
        left["mask"],
        right["mask"],
        shape,
        shape,
    )
    idx = out["match_indices"].ravel()
    a = np.flatnonzero((idx >= 0) & left["mask"].ravel())
    b = idx[a]
    valid = right["mask"].ravel()[b]
    p = left["kpts"][0, a[valid]]
    q = right["kpts"][0, b[valid]]
    if M is not None and len(p):
        d = np.linalg.norm(cv2.perspectiveTransform(p[None], M)[0] - q, axis=1)
    else:
        d = np.where(p[:, 0] >= q[:, 0], np.abs(p[:, 1] - q[:, 1]), np.inf)
    return np.array([len(a), len(p), (d <= 3.0).sum(), (d <= 5.0).sum()])
