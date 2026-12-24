"""Calibrated RGB diagnostic for the lightweight, physics-only Mac distribution."""

from pathlib import Path
import numpy as np, cv2 as cv, ctypes as ct
from sorbonne.model import STAND, shape_pose, robot_shapes, table_pose, cameras, RIG
from sorbonne.paper_uv import raster_records
from scipy.spatial import ConvexHull
from functools import lru_cache
import itertools, os

here = Path(__file__).parent
draw = ct.CDLL(os.environ["GIFTS_RASTER"]).draw
P = ct.c_void_p
draw.argtypes = [ct.c_int, ct.c_int, P, P, ct.c_int, P, P, ct.c_int, ct.c_int, P]
draw.restype = None
T = table_pose()


def mesh(g):
    if "vertices" in g:
        return np.array(g["vertices"])[np.array(g["faces"]).reshape(-1, 3)]
    p = np.array(list(itertools.product([-0.5, 0.5], repeat=3))) * g["size"]
    return p[ConvexHull(p).simplices]


@lru_cache(None)
def tex(path):
    if not path:
        return None
    t = cv.imread(str(path))
    return np.ascontiguousarray(t[:, :, ::-1]) if t is not None else None


@lru_cache(1)
def fixed():
    out = []
    for k, gs in STAND.items():
        for g in gs:
            col = (
                [0.37, 0.39, 0.415]
                if k == "working_surface"
                else [0.195, 0.22, 0.25]
                if "table" in k
                else [0.49, 0.52, 0.57]
            )
            out.append((None, shape_pose(g), mesh(g), col, None, None))
    for k, g in robot_shapes():
        col = (
            [0.029, 0.036, 0.042]
            if ("finger" in k or "knuckle" in k or "robotiq" in k)
            else [0.23, 0.37, 0.45]
        )
        out.append((k, shape_pose(g), mesh(g), col, None, None))
    return out


@lru_cache(6)
def warp(k):
    w, h = RIG[k]["size"]
    K, D = np.array(RIG[k]["K"]), np.array(RIG[k]["D"])
    uv = np.mgrid[:h, :w][::-1].transpose(1, 2, 0).copy().astype("f")
    return cv.undistortPoints(uv.reshape(-1, 1, 2), K, D, P=K).reshape(h, w, 2)


def render(env, task, keys=None):
    poses = env.controller.frames
    cams = cameras(poses)
    rows = list(fixed())
    objects = env.scene.truth["objects"]
    for spec in task.props():
        for row in raster_records(spec):
            v = row["data"]
            rows.append(
                (
                    None,
                    objects[spec["name"]]["pose"],
                    v[:, :3].reshape(-1, 3, 3),
                    row["diffuse"],
                    v[:, 6:],
                    tex(row["tex"]),
                )
            )
    batch = []
    for owner, m, t, color, uv, texture in rows:
        if owner:
            m = poses[owner] @ m
        t = np.einsum("ijk,lk->ijl", t, m[:3, :3]) + m[:3, 3]
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
        intensity = (
            0.55 + 0.47 * abs(np.einsum("ij,j->i", normal, [0.32, -0.4, 0.86]))[:, None]
        )
        colors = np.ascontiguousarray(
            intensity
            * (1 if texture is not None else 255 * np.sqrt(color))
            * np.ones((1, 3)),
            dtype="f",
        )
        batch.append((t.reshape(-1, 3), colors, uv, texture))
    imgs = {}
    for k in keys or cams:
        w, h = RIG[k]["size"]
        f = np.array(RIG[k]["K"])
        cam = np.linalg.inv(cams[k])
        buf = np.full((h, w, 3), 98, "f")
        z = np.full((h, w), 100, "f")
        for xyz, col, uv, texim in batch:
            p = np.einsum("ij,kj->ik", xyz, cam[:3, :3]) + cam[:3, 3]
            if p[:, 2].max() < RIG[k].get("near", 0.012):
                continue
            u = np.zeros((len(p), 5), "f")
            u[:, :2] = p[:, :2] / p[:, 2:].clip(0.005) * np.diag(f)[:2] + f[:2, 2]
            u[:, 2] = p[:, 2]
            if uv is not None:
                u[:, 3:] = uv
            a, b, addr = (
                (*texim.shape[:2], texim.ctypes.data)
                if texim is not None
                else (0, 0, None)
            )
            draw(
                w,
                h,
                buf.ctypes.data,
                z.ctypes.data,
                len(col),
                u.ctypes.data,
                col.ctypes.data,
                b,
                a,
                addr,
            )
        # Diffuse contact shadows on the table from the simulated object poses.
        tcam = cam @ T
        uvz = f @ tcam[:, [0, 1, 3]][:3]
        H = np.linalg.inv(uvz)
        uv = np.mgrid[:h, :w][::-1].transpose(1, 2, 0).astype("f")
        xy = cv.perspectiveTransform(uv.copy(), H)
        plane = abs(np.einsum("ijk,k->ij", xy, tcam[2, :2]) + tcam[2, 3] - z) < 0.004
        alpha = np.ones((h, w), "f")
        for spec in task.props():
            if spec["form"] == "ring":
                continue
            m = np.linalg.inv(T) @ objects[spec["name"]]["pose"]
            r = np.array(spec["size"][:2]) * 0.54
            centre = m[:2, 3] + [0.011, -0.01]
            px = uvz @ np.r_[centre, 1]
            px = px[:2] / px[2]
            dist = int(max(r) * f[0, 0] * 3 / max(0.2, (uvz @ np.r_[centre, 1])[2]))
            ys, xs = (
                slice(max(0, int(px[1]) - dist), max(0, int(px[1]) + dist)),
                slice(max(0, int(px[0]) - dist), max(0, int(px[0]) + dist)),
            )
            d = np.einsum("ijk,kl->ijl", xy[ys, xs] - centre, m[:2, :2]) / r
            alpha[ys, xs] *= 1 - 0.36 * np.exp(-1.3 * (d * d).sum(2))
        buf[plane] *= alpha[plane, None]
        im = cv.remap(
            np.clip(buf, 0, 255).astype("uint8"),
            warp(k),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        imgs[k] = cv.GaussianBlur(im, (3, 3), 0.65)
    return imgs
