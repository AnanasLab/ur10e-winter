"""Sparse artificial fir fitted to the stand, in Gifts COM coordinates.

The trunk, square planter and each wire share visual and physical geometry.
Flexible needles are visual only. No layout parameters enter the policy.
"""

from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from .festive import COM

SEED = 164021


def v3(x, y, z):
    return np.array([x, y, z], float)


def axis(a, b):
    z = b - a
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1] if abs(z[2]) < 0.9 else [1, 0, 0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def box(a, b, r):
    a, b = np.array(a), np.array(b)
    return dict(
        type="box",
        size=[r * 2, r * 2, np.linalg.norm(a - b)],
        q=R.from_matrix(axis(a, b)).as_quat(),
        p=(a + b) / 2,
    )


def hull(v):
    v = np.asarray(v)
    h = ConvexHull(v)
    f = h.simplices.copy()
    a, b, c = v[f].transpose(1, 0, 2)
    rev = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    f[rev] = f[rev, ::-1]
    good, ix = np.unique(f, return_inverse=True)
    return dict(vertices=v[good], faces=ix.reshape(-1, 3))


def planter():
    # A small wooden planter with a wider top edge.
    a = np.arange(4) * np.pi / 2 + np.pi / 4 + 0.21
    return hull(
        [
            [r * np.cos(t), r * np.sin(t), z]
            for r, z in ((0.060, 0), (0.067, 0.073))
            for t in a
        ]
    )


@lru_cache(None)
def branches():
    rng = np.random.default_rng(SEED)
    limbs = []
    # Height at stem, reach, rise, azimuths. Angles vary between tiers.
    for z, reach, rise, angles in (
        (0.142, 0.179, 0.023, (12, 72, 112, 157, 208, 256, 314)),
        (0.219, 0.147, 0.032, (35, 92, 139, 192, 230, 288, 345)),
        (0.286, 0.119, 0.040, (7, 64, 130, 181, 249, 304)),
        (0.351, 0.082, 0.039, (27, 105, 166, 241, 315)),
        (0.409, 0.044, 0.038, (3, 98, 182, 281)),
    ):
        for angle in angles:
            a = np.deg2rad(angle) + rng.uniform(-0.035, 0.035)
            r = reach + rng.uniform(-0.009, 0.009)
            base = v3(0, 0, z + rng.uniform(-0.008, 0.008))
            end = base + v3(
                r * np.cos(a), r * np.sin(a), rise + rng.uniform(-0.010, 0.010)
            )
            limbs.append((base, end))
    return limbs


def wires():
    yield v3(0, 0, 0.07), v3(0, 0, 0.485), 0.009
    for a, b in branches():
        yield a, b, 0.005


def solids():
    base = planter()
    base["vertices"][:, 2] -= COM
    yield dict(
        type="mesh", vertices=base["vertices"].tolist(), faces=base["faces"].tolist()
    )
    for a, b, radius in wires():
        g = box(a, b, radius)
        g["p"][2] -= COM
        yield g


PINE = [
    (0.027, 0.074, 0.026),
    (0.057, 0.127, 0.041),
    (0.113, 0.186, 0.074),
    (0.011, 0.038, 0.014),
]


def ring(profile, n=24):
    angle = np.arange(n) * 2 * np.pi / n
    v = np.vstack(
        [
            np.stack([r * np.cos(angle), r * np.sin(angle), np.full(n, z)], 1)
            for z, r in profile
        ]
    )
    i = np.arange((len(profile) - 1) * n)
    j = i + 1 - n * ((i + 1) % n == 0)
    f = np.vstack([np.stack([i, j, i + n], 1), np.stack([j, j + n, i + n], 1)])
    return v, f


def _batches():
    batches = defaultdict(list)

    def add(col, mesh, p=0, rot=None):
        v, f = mesh
        batches[tuple(col)].append(((v if rot is None else v @ rot.T) + p, f))

    def stick(a, b, r, c):
        a, b = np.asarray(a), np.asarray(b)
        add(
            c,
            ring(
                [
                    (0, 0),
                    (0, r),
                    (np.linalg.norm(b - a), r * 0.65),
                    (np.linalg.norm(b - a), 0),
                ],
                10,
            ),
            a,
            axis(a, b),
        )

    rng = np.random.default_rng(903)
    brown = (0.115, 0.046, 0.016)
    base = planter()
    add((0.42, 0.24, 0.112), (base["vertices"], base["faces"]))
    for a, b, radius in wires():
        stick(a, b, radius, brown)

    def brush(a, b, radius, density, lift=0.0):
        # Spiral strips along the wire. Bend the outer half up, and fan
        # the last needles into a round cap. The wire stays on the collider.
        frame = axis(a, b)
        length = np.linalg.norm(b - a)
        stick(a, b, 0.004, PINE[3])
        n = int(length * density)
        t = ((np.arange(n) + rng.random(n)) / n)[:, None]
        phase = np.arange(n) * 2.39996323 + rng.uniform(-0.11, 0.11, n)
        d = np.stack([np.cos(phase), np.sin(phase)], 1)
        radial = d[:, :1] * frame[:, 0] + d[:, 1:] * frame[:, 1]
        side = d[:, :1] * frame[:, 1] - d[:, 1:] * frame[:, 0]
        curl = np.maximum(t - 0.18, 0) / 0.82
        root = a + (b - a) * t + [0, 0, lift] * curl**2
        pitch = rng.uniform(0.08, 0.37, (n, 1)) + 1.20 * t**31
        blade = radial * np.cos(pitch) + frame[:, 2] * np.sin(pitch)
        tip = root + blade * radius * rng.uniform(0.86, 1.04, (n, 1))
        # Curl tips upward, leaving the space below each branch open.
        if lift:
            tip[:, 2] = np.maximum(
                tip[:, 2], root[:, 2] - radius * (1 - 0.58 * t[:, 0])
            )
        width = 0.00138 * (side + rng.uniform(-0.66, 0.66, (n, 1)) * radial)
        v = np.stack(
            (root - width, root + width, tip + width * 0.72, tip - width * 0.72), 1
        )
        visible = tip[:, 2] > 0.116
        v = v[visible]
        for c, part in zip(PINE, np.array_split(v[rng.permutation(len(v))], len(PINE))):
            ids = np.arange(len(part))[:, None] * 4
            add(c, (part.reshape(-1, 3), np.vstack((ids + [0, 1, 2], ids + [2, 3, 0]))))

    for a, b in branches():
        brush(a, b, 0.038 - 0.018 * a[2], 11100, 0.006)
    brush(v3(0, 0, 0.143), v3(0, 0, 0.455), 0.033, 8900)
    brush(v3(0, 0, 0.404), v3(0, 0, 0.48), 0.030, 12500)
    for c, chunks in batches.items():
        off = 0
        vs = []
        fs = []
        for v, f in chunks:
            vs.append(v)
            fs.append(f + off)
            off += len(v)
        yield c, (np.vstack(vs) - [0, 0, COM]).astype("f"), np.vstack(fs).astype("i")


@lru_cache(None)
def batches():
    return tuple(_batches())


@lru_cache(None)
def surface():
    import trimesh

    return trimesh.util.concatenate(
        [trimesh.Trimesh(v, f, process=False) for _, v, f in batches()]
    )


def draw(u, root):
    from pxr import UsdGeom as G, UsdShade as S, Gf, Vt
    from .paper import material

    for i, (c, v, f) in enumerate(batches()):
        path = root + "/Part" + str(i)
        z = G.Mesh.Define(u, path)
        z.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        z.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")))
        z.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        z.CreateSubdivisionSchemeAttr("none")
        z.CreateDoubleSidedAttr(True)
        z.CreateDisplayColorAttr([Gf.Vec3f(*map(float, c))])
        S.MaterialBindingAPI.Apply(z.GetPrim()).Bind(
            material(u, path + "Paint", tuple(map(float, c)))
        )


@lru_cache(None)
def raster():
    out = []
    for c, v, f in batches():
        tri = v[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-12)
        d = np.empty((len(f) * 3, 8), "f")
        d[:, :3] = tri.reshape(-1, 3)
        d[:, 3:6] = np.repeat(n, 3, axis=0)
        d[:, 6:] = 0.0
        out.append((c, d))
    return out


def raster_records(s):
    for i, (c, a) in enumerate(raster()):
        yield dict(
            data=a,
            path="/Props/" + s["name"] + "/Part" + str(i),
            owner=s["name"],
            material="prop",
            diffuse=c,
            rough=0.52,
            metal=0.08,
            tex=None,
        )
