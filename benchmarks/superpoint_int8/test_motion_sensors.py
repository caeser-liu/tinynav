"""Direction, time and order checks for the standalone motion diagnostic."""

import unittest
import cv2
import numpy as np
from motion_sensors import angle, integrated


class SensorTest(unittest.TestCase):
    def test_interpolated_times(self):
        t = 1_700_000_000_000_000_000 + np.arange(0, 110000001, 5000000)
        w = np.tile([1.0, 0, 0], (len(t), 1))
        for a, b in (
            (0, 100_000_000),
            (3_512_000, 84_136_000),
            (3_600, 300_000),
            (5_000_000, 110_000_000),
        ):
            R = integrated(t, w, t[0] + a, t[0] + b)
            ref = cv2.Rodrigues(np.array([1.0, 0.0, 0.0]) * ((b - a) * 1e-9))[0]
            np.testing.assert_allclose(R, ref, atol=1e-12, rtol=0)

    def test_linear_ramp(self):
        t = np.array([0, 10, 30, 50, 100], dtype=np.int64) * 1_000_000
        w = np.zeros((len(t), 3))
        w[:, 2] = 1e-8 * t
        R = integrated(t, w, 2_000_000, 87_000_000)
        self.assertAlmostEqual(
            angle(R), np.degrees(5 * (0.087**2 - 0.002**2)), places=10
        )

    def test_noncommuting_turns(self):
        t = np.array([0, 50, 100], dtype=np.int64) * 1_000_000
        w = np.array([[8.0, 0, 0], [0, 0, 0], [0, 6, 0]])
        x = cv2.Rodrigues(np.array([0.2, 0.0, 0.0]))[0]
        y = cv2.Rodrigues(np.array([0.0, 0.15, 0.0]))[0]
        R = integrated(t, w, t[0], t[-1])
        np.testing.assert_allclose(R, x @ y, atol=1e-12, rtol=0)
        self.assertGreater(angle((y @ x).T @ R), 1.0)
        self.assertGreater(angle(R @ R), 20.0)

    def test_interval_bounds(self):
        for a, b in ((-1, 10), (0, 11), (5, 5), (8, 3)):
            with self.assertRaises(ValueError):
                integrated(np.array([0, 10]), np.zeros((2, 3)), a, b)


if __name__ == "__main__":
    unittest.main()
