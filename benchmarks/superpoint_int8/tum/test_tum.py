"""Calibration-free tests for reference interpolation, association, and PnP direction."""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tum_data import K, SHAPE, synchronize, relative
from replay_pose import estimate_pose
import cv2


class Direction(unittest.TestCase):
    def test_exact_and_midpoint(self):
        # Negative equivalent quaternion on the right checks shortest-arc interpolation.
        g = np.array(
            [
                [t, x, 0.0, 0.0, *q]
                for t, x, q in [
                    (1.0, 1.0, [0, 0, 0, 1]),
                    (1.02, 1.4, -Rotation.from_euler("y", 4, degrees=True).as_quat()),
                    (1.08, 2.0, [0, 0, 0, 1]),
                    (1.09, 3.0, [0, 0, 0, 1]),
                ]
            ]
        )
        rgb = np.array([0.99, 1.0, 1.01, 1.02, 1.045, 1.087, 1.10])
        d, _, valid, a = synchronize(rgb, np.array([1.0, 1.02, 1.09]), g)
        np.testing.assert_array_equal(d, [0, 0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(valid, [0, 1, 1, 1, 0, 1, 0])
        self.assertTrue(np.isnan(a[4]).all())
        self.assertAlmostEqual(a[2, 0, 3], 1.2)
        np.testing.assert_allclose(
            a[2, :3, :3],
            Rotation.from_euler("y", 2, degrees=True).as_matrix(),
            atol=1e-10,
        )
        t = relative(a[2], a[3])
        np.testing.assert_allclose(a[2] @ t, a[3], atol=1e-11)
        np.testing.assert_allclose(
            relative(a[1], a[3]), relative(a[1], a[2]) @ t, atol=1e-11
        )

    def test_pnp_transform_direction(self):
        u, v = np.meshgrid(np.arange(108, 552, 37), np.arange(85, 391, 34))
        current = np.stack([u.ravel(), v.ravel()], axis=1)
        Z = np.linspace(0.8, 3.2, len(current))
        np.random.default_rng(1729).shuffle(Z)
        xyz = (
            np.column_stack([current, np.ones(len(current))])
            @ np.linalg.inv(K).T
            * Z[:, None]
        )
        base = np.eye(4)
        base[:3, :3] = Rotation.from_rotvec([0.24, 0.21, -0.04]).as_matrix()
        base[:3, 3] = [2.1, -1.0, 5.4]
        later_in_prev = np.eye(4)
        later_in_prev[:3, :3] = Rotation.from_rotvec([0.01, -0.07, 0.022]).as_matrix()
        later_in_prev[:3, 3] = [0.065, -0.018, 0.02]
        later = base @ later_in_prev
        q = (xyz @ later_in_prev[:3, :3].T + later_in_prev[:3, 3]) @ K.T
        previous = q[:, :2] / q[:, 2, None]
        depth = np.zeros(SHAPE, np.float32)
        depth[current[:, 1], current[:, 0]] = Z
        cv2.setRNGSeed(17)
        ok, est, _, _, inliers = estimate_pose(previous, current, depth, K)
        self.assertTrue(ok)
        self.assertEqual(len(inliers), len(current))
        np.testing.assert_allclose(est, relative(base, later), atol=3e-6)
        self.assertGreater(np.linalg.norm(est - relative(later, base)), 0.12)
        depth[:] = 0
        self.assertFalse(estimate_pose(previous, current, depth, K)[0])


if __name__ == "__main__":
    unittest.main()
