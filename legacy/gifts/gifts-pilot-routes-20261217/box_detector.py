"""Metric detector. All observations are predictions from the RGB network."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2 as cv
from geometry import rect, wrap, bounds
from box_volume import XY0, STEP, Lift, tensor


@dataclass
class Candidate:
    xy: np.ndarray
    size: np.ndarray
    height: float
    yaw: float
    score: float
    rectangular: float
    alignment: float

    def as_gift(self, views):
        from perception import Gift

        return Gift(
            self.xy,
            rect(self.xy, self.size, self.yaw),
            self.height,
            self.yaw,
            self.size,
            "box",
            self.score,
            views,
        )


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def decode(z, threshold=0.32):
    # Centerness is localised by a peak. Nearby cells also regress the offset
    # to that same object, allowing sub-cell centre and angle estimates.
    prob = sigmoid(z[0])
    y, x = np.nonzero((prob >= threshold) & (prob >= cv.dilate(prob, np.ones((3, 3), np.uint8))))
    idx = np.argsort(-prob[y, x])
    out = []
    for i in idx:
        u, v = int(x[i]), int(y[i])
        if u < 1 or v < 1 or u >= prob.shape[1] - 1 or v >= prob.shape[0] - 1:
            continue
        ys = slice(v - 1, v + 2)
        xs = slice(u - 1, u + 2)
        wt = prob[ys, xs].astype(float) ** 2
        wt /= max(wt.sum(), 1.0e-8)
        a = np.einsum("ijk,jk->i", z[:, ys, xs], wt)
        local = np.indices((3, 3), float)[::-1] - 1.0
        offset = np.einsum("ijk,jk->i", local, wt)
        center = XY0 + STEP * (np.array([u, v]) + offset) + a[2:4] * 0.015
        if np.any(center < bounds[:2]) or np.any(center > bounds[2:]):
            continue
        h = float(0.060 + 0.040 * a[4])
        size = np.exp(np.clip(a[5:7], -3.0, 2.0)) * [0.096, 0.067]
        # Four-fold axes are well conditioned all the way to an exact square.
        # The second harmonic selects the longer of the two possible axes.
        t = 0.25 * np.arctan2(a[8], a[7])
        if a[9] * np.cos(t * 2) + a[10] * np.sin(t * 2) < 0:
            t += np.pi / 2
        if size[0] < size[1]:
            size = size[::-1].copy()
        if h < 0.003 or np.min(size) < 0.009:
            continue
        if any(np.linalg.norm(g.xy - center) < 0.34 * (g.size[1] + size[1]) for g in out):
            continue
        out.append(
            Candidate(
                center,
                size,
                h,
                float(wrap(t)),
                float(prob[v, u]),
                float(sigmoid(a[1])),
                float(np.hypot(*a[7:9])),
            )
        )
    return out


class Detector:
    def __init__(self, path=None):
        self.net = cv.dnn.readNetFromONNX(str(path or Path(__file__).with_name("detector.onnx")))
        self.lift = Lift()

    def volume(self, vol, threshold=0.32):
        self.net.setInput(tensor(vol))
        return decode(self.net.forward()[0], threshold)

    def candidates(self, cams, maps, threshold=0.32, *, cached=False):
        if len(maps) < 2:
            return []
        return self.volume(self.lift(cams, maps, cached=cached), threshold)
