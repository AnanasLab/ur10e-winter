"""Numerical regression tests for pose projection, symmetry and metrics."""

import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2 as cv
from geometry import Q0, rect, rig
from box_pose import COLS, ROWS, OFFSET, frames, jacobian, profile_targets, projection, adjust, normalise
from box_volume import Z, H, W, XY0, STEP, projection as plane_projection
from footprint import overlap


class Tests(unittest.TestCase):
    def setUp(self):
        self.cams = rig(Q0)
        self.b = np.array(
            [[0.12, -0.07, 0.115, 0.087, 0.041, 0.22], [-0.08, 0.046, 0.14, 0.059, 0.093, -1.43]]
        )

    def test_overlap(self):
        p = rect([0.4122121831, -0.012705011], [0.17573818, 0.1713542566], -2.87800908)
        q = rect([0.4123336346, -0.012800292], [0.17607767, 0.1716110243], 0.264023432)
        self.assertGreater(overlap(p, q), 0.99)
        self.assertLessEqual(overlap(p, q), 1.0)
        self.assertAlmostEqual(overlap(p, q), overlap(q, p))
        self.assertAlmostEqual(overlap(p, p[::-1]), 1.0)
        self.assertEqual(overlap(p, p + 1.0), 0.0)
        a = rect([0.0, 0.0], [0.10, 0.04], 0.0)
        self.assertAlmostEqual(overlap(a, a + [0.05, 0]), 1.0 / 3)
        self.assertAlmostEqual(overlap(a, a + [0.10, 0]), 0.0)
        rng = np.random.default_rng(410)
        for _ in range(100):
            u, v = rng.uniform(-0.15, 0.15, 2)
            other = rect(p.mean(0) + [u, v], rng.uniform(0.02, 0.24, 2), rng.normal())
            actual = overlap(other, p)
            self.assertGreaterEqual(actual, 0.0)
            self.assertLessEqual(actual, 1.0)
            self.assertAlmostEqual(actual, overlap(p, other[::-1]))
            self.assertAlmostEqual(actual, overlap(p * 1000.0, other * 1000.0))

    def test_strips(self):
        p, n, t, s = frames(self.b)
        xyz = (p[:, :, :, None, :] + n[:, :, None, None, :] * OFFSET[None, None, None, :, None]).reshape(
            -1, 2
        )
        for cam in self.cams.values():
            uv = projection(cam, self.b, p, n, t, s)
            true = cam.project(xyz, np.repeat(self.b[:, 4], 4 * ROWS * COLS)).reshape(uv.shape)
            self.assertLess(np.max(abs(uv - true)), 0.0002)

    def test_volume(self):
        x, y = np.meshgrid(np.arange(W), np.arange(H))
        grid = np.stack([x, y], -1).reshape(-1, 2) * STEP + XY0
        for cam in self.cams.values():
            planes = plane_projection(cam, cam.wh)
            for j in (0, 7, 15):
                p = cv.convertMaps(*planes[j], cv.CV_32FC2)[0].reshape(-1, 2)
                self.assertLess(np.max(abs(p - cam.project(grid, Z[j]))), 0.017)

    def test_jacobian(self):
        rng = np.random.default_rng(866)
        labels = {k: np.ones(tuple(c.wh[::-1]), np.uint8) for k, c in self.cams.items()}
        delta = rng.normal(0, [0.00012, 0.00012, 0.00010, 0.00015, 0.00012, 0.001], self.b.shape)
        y = profile_targets(self.b, self.b + delta, self.cams, np.ones(2), labels).reshape(len(self.b), -1)
        a = jacobian(self.b, self.cams)
        dx = delta[:, [0, 1, 2, 3, 5, 4]] * [1000, 1000, 1000, 1000, 50, 1000]
        model = np.einsum("ijk,ik->ij", a, dx)
        ok = y > -100
        self.assertLess(np.max(abs(model - y)[ok]), 0.002)
        fit, _ = adjust(self.b, a, y, ok.astype(float))
        self.assertLess(np.max(abs(fit - self.b - delta)), 0.00002)

    def test_orientation(self):
        b = self.b.copy()
        b[:, [2, 3]] = b[:, [3, 2]]
        b[:, 5] += np.pi / 2
        np.testing.assert_allclose(self.b, normalise(b), atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
