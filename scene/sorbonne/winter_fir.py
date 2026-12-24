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

# Fitted from silhouettes in the four stand cameras, 17 Dec 2026.
# Approximate millimetres and degrees, not measured object dimensions.
# Each row gives stem height, azimuth, horizontal reach, rise and needle length.
BRANCHES = (
    (137, 22, 167, 7, 32),
    (134, 82, 172, 13, 31),
    (135, 132, 168, -3, 27),
    (135, 182, 168, 7, 40),
    (141, -144, 184, 20, 35),
    (135, -97, 163, -1, 32),
    (135, -30, 164, 24, 35),
    (220, 38, 143, 18, 31),
    (210, 103, 150, 6, 33),
    (222, 126, 147, 33, 33),
    (222, -174, 138, 41, 33),
    (218, -101, 133, 24, 32),
    (212, -77, 134, 19, 33),
    (207, -23, 133, 21, 33),
    (285, -1, 90, 35, 32),
    (294, 84, 97, 33, 32),
    (289, 127, 112, 36, 34),
    (284, -202, 132, 16, 35),
    (279, -98, 118, 9, 32),
    (273, -35, 105, 33, 32),
    (349, 43, 75, 22, 31),
    (344, 115, 87, 7, 32),
    (339, 161, 88, 48, 39),
    (342, -96, 81, 28, 35),
    (343, -43, 58, 38, 32),
    (398, 5, 39, 19, 32),
    (402, 105, 31, 7, 31),
    (413, -179, 30, 24, 30),
    (400, -90, 39, 17, 33),
)
# The stem emerges at the planter centre and leans slightly toward its tip.
ROOT = np.array([0., 0., 0.070])
STEM = np.array([10, 6, 478]) * 0.001

def stem_at(height):
    return ROOT + (STEM - ROOT) * ((height - ROOT[2]) / (STEM[2] - ROOT[2]))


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
    limbs = []
    for height, azimuth, reach, rise, length in BRANCHES:
        t = np.deg2rad(azimuth)
        a = stem_at(0.001 * height)
        b = a + 0.001 * v3(reach * np.cos(t), reach * np.sin(t), rise)
        limbs.append((a, b, 0.001 * length))
    return limbs


BRANCH_HALF_WIDTH = .005


def wires(stem=STEM):
    yield ROOT, stem, 0.009
    for a, b, _ in branches():
        yield a, b, BRANCH_HALF_WIDTH


def solids(*, offset=(0, 0, -COM), stem=STEM):
    base = planter()
    base["vertices"] += offset
    yield dict(
        type="mesh", vertices=base["vertices"].tolist(), faces=base["faces"].tolist()
    )
    for a, b, radius in wires(stem):
        g = box(a, b, radius)
        g["p"] += offset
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

    def brush(a, b, radius, density):
        # Spiral strips around each wire, fanning into a round cap at its tip.
        frame = axis(a, b)
        length = np.linalg.norm(b - a)
        stick(a, b, 0.004, PINE[3])
        n = int(length * density)
        t = ((np.arange(n) + rng.random(n)) / n)[:, None]
        phase = np.arange(n) * 2.39996323 + rng.uniform(-0.11, 0.11, n)
        d = np.stack([np.cos(phase), np.sin(phase)], 1)
        radial = d[:, :1] * frame[:, 0] + d[:, 1:] * frame[:, 1]
        side = d[:, :1] * frame[:, 1] - d[:, 1:] * frame[:, 0]
        root = a + (b - a) * t
        pitch = rng.uniform(0.08, 0.37, (n, 1)) + 1.20 * t**31
        blade = radial * np.cos(pitch) + frame[:, 2] * np.sin(pitch)
        tip = root + blade * radius * rng.uniform(0.86, 1.04, (n, 1))
        width = 0.00138 * (side + rng.uniform(-0.66, 0.66, (n, 1)) * radial)
        v = np.stack(
            (root - width, root + width, tip + width * 0.72, tip - width * 0.72), 1
        )
        for c, part in zip(PINE, np.array_split(v[rng.permutation(len(v))], len(PINE))):
            ids = np.arange(len(part))[:, None] * 4
            add(c, (part.reshape(-1, 3), np.vstack((ids + [0, 1, 2], ids + [2, 3, 0]))))

    for a, b, length in branches():
        brush(a, b, length, 11100)
    brush(stem_at(0.138), STEM, 0.025, 10900)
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
def extent():
    # Metadata describes this mesh, independent of the scoring and spawn radii.
    points = np.vstack([v for _, v, _ in batches()])
    return tuple(map(float, np.ptp(points, axis=0)))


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


def raster_data(v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-12)
    d = np.empty((len(f) * 3, 8), "f")
    d[:, :3] = tri.reshape(-1, 3)
    d[:, 3:6] = np.repeat(n, 3, axis=0)
    d[:, 6:] = 0.0
    return d


@lru_cache(None)
def raster():
    return [(c, raster_data(v, f)) for c, v, f in batches()]


def raster_records(s):
    for i, (c, a) in enumerate(raster()):
        yield dict(
            data=a,
            path="/Props/" + s["name"] + "/Part" + str(i),
            owner=s["name"],
            material="prop",
            two_sided=c in PINE,
            diffuse=c,
            rough=0.52,
            metal=0.08,
            tex=None,
        )
