"""Unit tests with seeded synthetic points, no GPU and no recordings."""

import ctypes as C
import tempfile
from pathlib import Path
import unittest
import subprocess

import cv2
import numpy as np

from order_controls import K, pnp, project, refit, shared, sort_key, score, transform


def scene(angle=0.1):
    rng = np.random.default_rng(1991)
    X = rng.uniform([-0.6, -0.5, 1.2], [0.6, 0.5, 2.8], (140, 3)).astype("f")
    target = np.array([angle, -0.13 * angle, 0.2 * angle, 0.04, -0.012, 0.006])
    uv, _ = cv2.projectPoints(X, target[:3], target[3:], K, None)
    uv = uv.reshape(-1, 2)
    uv += rng.normal(size=uv.shape) * 0.45
    uv[::9] += rng.normal(size=uv[::9].shape) * 56
    p = X @ K.T
    points = np.column_stack((X, uv, p[:, :2] / p[:, 2:3])).astype("f")
    return points, target


class Geometry(unittest.TestCase):
    def test_matched_set(self):
        z, _ = scene()
        a, b = shared(z[2:], z[-2::-1])
        self.assertEqual(len(a), len(z) - 3)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(a[sort_key(a)], b[sort_key(b)])
        with self.assertRaises(ValueError):
            shared(z, np.vstack([z, z[0]]))
        changed = z.copy()
        changed[0, 0] += 0.1
        with self.assertRaises(ValueError):
            shared(z, changed)

    def test_jacobian(self):
        z, rt = scene()
        X = z[:, :3].astype(float)
        _, J = project(X, rt)
        for i in range(6):
            dx = np.zeros(6)
            dx[i] = 1e-6
            num = (project(X, rt + dx)[0] - project(X, rt - dx)[0]).ravel() / 2e-6
            np.testing.assert_allclose(J[:, i], num, atol=3e-6, rtol=1e-8)

    def test_solve(self):
        m, truth = scene()
        f = pnp(m)
        old = transform(f).copy()
        losses = []
        target = transform((truth[:3], truth[3:], None))
        a = refit(m, f, losses)
        self.assertTrue(np.all(np.diff(losses) < 0))
        np.testing.assert_array_equal(transform(f), old)
        self.assertLess(score(a, target)[2], 3.0)
        self.assertIsNone(pnp(m[:5]))
        self.assertIsNone(refit(m, None))
        self.assertFalse(score(None, target)[-1])


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        lib = Path(cls.folder.name) / "refine.so"
        src = Path(__file__).with_name("refine.cpp")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(lib),
            ],
            check=True,
        )
        cls.fn = C.CDLL(str(lib)).refine3
        cls.fn.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
        cls.fn.restype = C.c_int
        cls.k = K[(0, 1, 0, 1), (0, 1, 2, 2)].copy()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_arbitrary_layouts(self):
        for a in [0.0, 1e-7, 9e-4, 1.1e-3, 0.05, 0.26]:
            m, t = scene(a)
            x0 = t.copy()
            x0[3:] += [-0.023, 0.013, -0.012]
            f = (x0[:3, None], x0[3:, None], np.arange(len(m)))
            hist = []
            rr = refit(m, f, hist)
            for stride in (5, 7):
                x = x0.copy()
                q = m[:, :stride].copy()
                n = self.fn(
                    q.ctypes.data, len(m), stride, self.k.ctypes.data, x.ctypes.data
                )
                self.assertEqual(n, len(hist) - 1)
                np.testing.assert_allclose(
                    x, np.vstack(rr[:2]).ravel(), rtol=0, atol=2e-11
                )

    def test_bad_arguments(self):
        m, r = scene()
        for n, j in ((5, 7), (140, 4), (140, 7)):
            x = r.copy()
            q = m.copy()
            if n == 140 and j == 7:
                q[0, 2] = np.nan
            rc = self.fn(q.ctypes.data, n, j, self.k.ctypes.data, x.ctypes.data)
            self.assertEqual(rc, -1)
            np.testing.assert_array_equal(x, r)


if __name__ == "__main__":
    unittest.main()
