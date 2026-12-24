"""Calibrated lift of monocular evidence into a metric volume, in metres."""

import cv2 as cv
import numpy as np

VIEWS = ("left", "right", "shoulder_down", "wrist")
STEP = 0.005
W, H = 288, 128
XY0 = -0.5 * STEP * (np.array([W, H]) - 1.0)
Z = np.arange(1, 17) * 0.010
SHAPE = (len(VIEWS), len(Z), H, W, 2)


def pack(scores, cached=False):
    if cached:
        # Cached native predictions are before the display resize, quantised to 8 bits.
        top, side, border = cv.split(scores)
        pair = cv.addWeighted(top, 144 / 255, side, -94 / 255, 111)
    else:
        top, side, border = scores[0], scores[2], scores[4]
        pair = cv.addWeighted(top, 144.0, side, -94.0, 111.0, dtype=cv.CV_8U)
        border = cv.convertScaleAbs(border, alpha=255.0)
    return cv.merge([pair, border])


def projection(cam, wh):
    sx, sy = np.array(wh) / cam.wh
    A = np.array([[sx, 0, (sx - 1.0) * 0.5], [0, sy, (sy - 1.0) * 0.5], [0, 0, 1]])
    K = A @ cam.K
    P = cam.P
    base = P[:3] @ np.array([[STEP, 0, XY0[0]], [0, STEP, XY0[1]], [0, 0, 0.0], [0, 0, 1.0]])
    grid = []
    for height in Z:
        # Inverse projection to the chosen z plane followed by calibrated lens distortion.
        q = base.copy()
        q[:, 2] += P[:3, 2] * height
        if abs(np.linalg.det(q)) < 1.0e-13:
            grid.append(None)
            continue
        m, n = cv.initUndistortRectifyMap(K, cam.D, None, np.linalg.inv(q), (W, H), cv.CV_16SC2)
        # Points behind a rotated or unusually low wrist camera are unobserved.
        if q[2, 2] + min(q[2, 0] * (W - 1), 0) + min(q[2, 1] * (H - 1), 0) < 0.012:
            y, x = np.ogrid[:H, :W]
            m[q[2, 2] + q[2, 0] * x + q[2, 1] * y < 0.012] = -1
        grid.append((m, n))
    return grid


class Lift:
    """One cached calibration per view. A change in robot pose invalidates just that view."""

    def __init__(self):
        self.last = {}

    def __call__(self, cams, maps, *, cached=False):
        vol = np.zeros(SHAPE, np.uint8)
        for i, k in enumerate(VIEWS):
            cam = cams.get(k)
            if k not in maps or cam is None or not np.isfinite(cam.P).all():
                continue
            image = pack(maps[k], cached)
            wh = image.shape[1::-1]
            key = (wh, cam.K.tobytes(), cam.D.tobytes(), cam.P.tobytes(), cam.wh.tobytes())
            if k not in self.last or key != self.last[k][0]:
                self.last[k] = key, projection(cam, wh)
            for j, proj in enumerate(self.last[k][1]):
                if proj is not None:
                    cv.remap(image, *proj, cv.INTER_LINEAR, dst=vol[i, j], borderMode=cv.BORDER_CONSTANT)
        return vol


def tensor(vol):
    x = np.ascontiguousarray(vol.transpose(0, 1, 4, 2, 3), np.float32)
    x[:, :, 0] -= 111.0
    x *= 1.0 / 144.0
    return x.reshape(1, -1, H, W)
