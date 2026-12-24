"""Reproject physical edge strips and refine a cuboid using all available views.

Length, width and height are in metres. A strip runs from the inside of a lid
towards the outside. The edge network predicts a distribution along each row
plus probability mass for a missing or occluded edge.
"""

from dataclasses import dataclass
from pathlib import Path
import cv2 as cv
import numpy as np
from geometry import rect, wrap

ROWS, COLS = 16, 48
SAMPLE = 0.001
OFFSET = (np.arange(COLS) - 0.5 * (COLS - 1)) * SAMPLE
FRACTION = (np.arange(ROWS) - 0.5 * (ROWS - 1)) / ROWS * 0.94


def frames(boxes):
    xy = boxes[:, :2]
    a = boxes[:, 5]
    u = np.column_stack([np.cos(a), np.sin(a)])
    v = u[:, ::-1] * [-1, 1]
    normal = np.stack([u, v, -u, -v], 1)
    tangent = normal[:, :, ::-1] * [-1, 1]
    perpendicular = boxes[:, [2, 3, 2, 3]] * 0.5
    length = boxes[:, [3, 2, 3, 2]]
    pos = xy[:, None, :] + normal * perpendicular[:, :, None]
    s = FRACTION * length[:, :, None]
    p = pos[:, :, None, :] + tangent[:, :, None, :] * s[:, :, :, None]
    return p, normal, tangent, s


def projection(camera, b, p, normal, tangent, s):
    # Homography for every face strip. A rigid top plane permits exact
    # undistortion and projection using OpenCV's native map generator.
    m = np.zeros((len(b), 4, 4, 3), float)
    m[:, :, :2, 0] = normal * SAMPLE
    m[:, :, :2, 1] = tangent * (s[:, :, 1:2] - s[:, :, 0:1])
    m[:, :, :2, 2] = p[:, :, 0, :] + normal * OFFSET[0]
    m[:, :, 2, 2] = b[:, None, 4]
    m[:, :, 3, 2] = 1.0
    q = camera.P[:3] @ m.reshape(-1, 4, 3)
    inv = np.linalg.pinv(q)
    # Keep the projection shape identical for real and training cameras.
    uv = np.empty((len(q), ROWS, COLS, 2), "f")
    for i, H in enumerate(inv):
        cv.initUndistortRectifyMap(camera.K, camera.D, None, H, (COLS, ROWS), cv.CV_32FC2, uv[i])
        if q[i, 2, 2] + min(q[i, 2, 0] * (COLS - 1), 0) + min(q[i, 2, 1] * (ROWS - 1), 0) < 0.012:
            y, x = np.ogrid[:ROWS, :COLS]
            uv[i][q[i, 2, 2] + q[i, 2, 0] * x + q[i, 2, 1] * y < 0.012] = -5
    return uv.reshape(-1, COLS, 2)


def get_strips(b, cams, rgb, maps, *, cached=False):
    p, normal, tangent, s = frames(b)
    rows = []
    for name, c in cams.items():
        uv = projection(c, b, p, normal, tangent, s)
        v = cv.remap(rgb[name], uv, None, cv.INTER_LINEAR)
        seg = maps[name]
        if cached:
            scale = np.array(seg.shape[1::-1], dtype="f") / np.array(c.wh, dtype="f")
            q = cv.remap(seg, (uv + 0.5) * scale - 0.5, None, cv.INTER_LINEAR)
        else:
            q = np.stack([cv.remap(seg[i], uv, None, cv.INTER_LINEAR) for i in (0, 2, 4)], axis=2)
            q = cv.convertScaleAbs(q, alpha=255.0)
        rows.append(np.concatenate([v, q], 2).reshape(len(b), 4, ROWS, COLS, 6))
    return np.stack(rows, 1)


def profile_targets(b, true, cams, instances, labels):
    """Project ground truth into each *perturbed* box for supervision only."""
    p, n, t, s = frames(b)
    edges, tn, tt, ts = frames(true)
    angular = np.sum(n * tn, axis=2)[:, :, None]
    mid = edges.mean(2)
    out = np.full((len(b), len(cams), 4, ROWS), -1000.0, "f")
    for view, (name, c) in enumerate(cams.items()):
        eye = c.eye
        k = ((eye[2] - b[:, 4]) / (eye[2] - true[:, 4]))[:, None, None]
        target = eye[:2] + (mid - eye[:2]) * k
        delta = ((target[:, :, None, :] - p) * tn[:, :, None, :]).sum(3) / angular
        pt = p + delta[:, :, :, None] * n[:, :, None, :]
        along = np.sum((pt - target[:, :, None, :]) * tt[:, :, None, :], axis=3)
        visible = (abs(delta) < 0.0234) & (abs(along) < true[:, [3, 2, 3, 2], None] * 0.49 * k)
        # Sample just inside the true face. The depth pass excludes gripper, tree and other lids.
        inside = pt - 0.0035 * tn[:, :, None, :]
        uv = c.project(inside.reshape(-1, 2), np.repeat(b[:, 4], 4 * ROWS)).reshape(-1, ROWS, 2).astype("f")
        ids = cv.remap(labels[name], uv, None, cv.INTER_NEAREST).reshape(len(b), 4, ROWS)
        visible &= ids == instances[:, None, None]
        out[:, view] = np.where(visible, delta / SAMPLE, -1000.0)
    return out


def jacobian(b, cams):
    """Linearised change in normal distance for dx,dy,dl,dw,50*dtheta,dz in mm."""
    p, n, t, s = frames(b)
    eye = np.array([c.eye for c in cams.values()])
    baseline = p[:, None, :, :, :] - eye[None, :, None, None, :2]
    h = eye[None, :, 2] - b[:, None, 4]
    d = np.sum(baseline * n[:, None, :, None, :], axis=4) / np.maximum(h[:, :, None, None], 0.02)
    a = np.zeros((*d.shape, 6))
    a[..., :2] = n[:, None, :, None, :]
    a[:, :, ::2, :, 2] = 0.5
    a[:, :, 1::2, :, 3] = 0.5
    a[..., 4] = -s[:, None, :, :] / 0.050
    a[..., 5] = d
    return a.reshape(len(b), -1, 6)


def vector(o):
    return np.array([*o.xy, *o.size, o.height, o.yaw], float)


def normalise(b):
    x = b.copy()
    swap = x[:, 2] < x[:, 3]
    x[swap, 2:4] = x[swap, 2:4][:, ::-1]
    x[swap, 5] += np.pi / 2
    x[:, 5] = wrap(x[:, 5])
    return x


def estimates(logits):
    # The missing-edge state is trained with logit 0. Localise only one mode
    # so a printed border and an outer contour cannot average to a false edge.
    z = logits.reshape(-1, COLS)
    peak = z.argmax(1)
    peak_val = z.max(1, keepdims=True)
    scale = np.maximum(peak_val, 0.0)
    score = np.exp(z - scale)
    total = score.sum(1, keepdims=True) + np.exp(-scale)
    d = np.arange(COLS) - peak[:, None]
    local = score * (np.abs(d) <= 3)
    mass = local.sum(1, keepdims=True).clip(min=1.0e-7)
    dbar = (local * d).sum(1, keepdims=True) / mass
    mean = peak[:, None] + dbar - 0.5 * (COLS - 1)
    var = np.sum(local * (d - dbar) ** 2, axis=1, keepdims=True) / mass
    weight = (mass / total) ** 1.65 / (1.0 + np.maximum(0.0, var - 0.45) * 0.61)
    return mean[:, 0], weight[:, 0]


def adjust(b, A, dt, weight):
    # Solve for all parameters together. A weak prior keeps unconstrained axes
    # near the proposal when one edge is occluded in every camera.
    prior = np.diag([0.34, 0.34, 0.084, 0.084, 0.14, 0.12])
    trans = A.transpose(0, 2, 1)
    w = weight
    for scale in (5.5, 2.9, 1.9, 1.55):
        wa = trans * w[:, None, :]
        normal = np.einsum("ijk,ikl->ijl", wa, A) + prior
        rhs = np.einsum("ijk,ik->ij", wa, dt)[:, :, None]
        delta = np.linalg.solve(normal, rhs)[:, :, 0]
        error = np.einsum("ijk,ik->ij", A, delta) - dt
        w = weight / (1.0 + (error / scale) ** 2)
    step = delta[:, [0, 1, 2, 3, 5, 4]] * [0.001, 0.001, 0.001, 0.001, 0.001, 0.020]
    # Trust region for the first-order rotation and perspective linearisation.
    limit = np.array([0.019, 0.019, 0.030, 0.030, 0.023, 0.31])
    step *= np.minimum(1.0, 1.0 / np.maximum(1.0e-9, np.max(abs(step) / limit, axis=1)))[:, None]
    out = b + step
    out[:, 2:5] = np.maximum(out[:, 2:5], [0.012, 0.012, 0.005])
    return out, error


@dataclass
class Fit:
    box: np.ndarray
    strength: float
    weak: float
    per_view: np.ndarray
    error: float

    def gift(self, obj):
        from dataclasses import replace

        x, y, l, w, z, a = self.box
        center = np.array([x, y])
        size = np.array([l, w])
        return replace(
            obj, xy=center, size=size, height=float(z), yaw=float(a), kind="box", poly=rect(center, size, a)
        )


class Pose:
    def __init__(self, path=None):
        self.net = cv.dnn.readNetFromONNX(str(path or Path(__file__).with_name("edges.onnx")))

    def measure(self, b, cams, images, maps, *, cached=False):
        strips = get_strips(b, cams, images, maps, cached=cached).reshape(-1, ROWS, COLS, 6)
        batch = np.empty((len(strips), 7, ROWS, COLS), "f")
        batch[:, :6] = strips.transpose(0, 3, 1, 2)
        batch[:, :6] *= 1.0 / 127.5
        batch[:, :6] -= 1.0
        batch[:, 6] = OFFSET / (SAMPLE * 24.0)
        self.net.setInput(batch)
        dt, wt = estimates(self.net.forward())
        return dt.reshape(len(b), -1), wt.reshape(len(b), -1)

    def refine(self, b, cams, images, maps, iterations=2, *, cached=False):
        if not len(b):
            return []
        b = np.array(b, dtype=float)
        for _ in range(iterations):
            dt, wt = self.measure(b, cams, images, maps, cached=cached)
            b, err = adjust(b, jacobian(b, cams), dt, wt)
        # The two most informative views can carry a face when the others
        # are outside the image or see a different object in front.
        weight = wt / (1.0 + (err / 2.6) ** 2)
        faces = weight.reshape(len(b), len(cams), 4, ROWS).mean(3)
        evidence = np.sort(faces, axis=1)[:, -2:, :].mean(1)
        consistency = (np.abs(err) * weight).sum(1) / np.maximum(weight.sum(1), 1.0e-7)
        return [
            Fit(v, float(g.mean()), float(g.min()), f, float(e))
            for v, g, f, e in zip(normalise(b), evidence, faces, consistency)
        ]
