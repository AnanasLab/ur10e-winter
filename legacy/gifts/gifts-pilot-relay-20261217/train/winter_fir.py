"""Winter fir in the local centre-of-mass frame used by Gifts.

Adapted from Winter, without the ornament sockets and their clearance cuts.
Every renderer sees the same indexed mesh. The physics shapes use the same
branch centre lines, as in Winter. No asset data enter the perception model.
"""

from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from .festive import COM

SOURCE = {
    "winter.py": "711735ae628560c8d5d277046041b11b1216b264e91595c4e66ba986a9ed927b",
    "winter_visual.py": "d36644f8d297d24f7e89d0f6589b6d4846566665fde3a7b6b38add17b46976bf",
    "winter_layout.py": "721401a338ae974d19fec3b9717387c5ef2d5237955d84ba3607bee21b95d217",
}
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


def lathe(profile, n=24):
    a = np.arange(n) * 2 * np.pi / n
    return hull([[r * np.cos(t) * 0.001, r * np.sin(t) * 0.001, z * 0.001] for r, z in profile for t in a])


@lru_cache(None)
def branches():
    rng = np.random.default_rng(SEED)
    limbs = []
    for i, (r, z, n) in enumerate([(0.231, 0.141, 7), (0.184, 0.293, 5), (0.137, 0.445, 4)]):
        for a in np.linspace(-0.09, np.pi + 0.09, n) + rng.uniform(-0.022, 0.022, n):
            unit = v3(np.cos(a), np.sin(a), 0)
            h = z + rng.uniform(-0.003, 0.003)
            b = unit * (r + rng.uniform(-0.004, 0.004)) + v3(0, 0, h + 0.017)
            limbs.append([[0.0, 0.0, h - 0.022], b.tolist()])
        for a in np.linspace(np.pi + 0.46, 2 * np.pi - 0.46, n - 1):
            limbs.append(
                [
                    [0.0, 0.0, z - 0.024],
                    [0.89 * r * np.cos(a), 0.80 * r * np.sin(a), z + 0.016],
                ]
            )
    return limbs


def boughs():
    rng = np.random.default_rng(405)
    for i, (z, r, n) in enumerate(
        [
            (0.094, 0.181, 10),
            (0.165, 0.225, 13),
            (0.211, 0.202, 12),
            (0.259, 0.188, 11),
            (0.311, 0.177, 11),
            (0.36, 0.145, 9),
            (0.406, 0.118, 8),
            (0.455, 0.099, 7),
            (0.49, 0.077, 6),
        ]
    ):
        for j in range(n):
            a = 2 * np.pi * (j + i * 0.43) / n + rng.uniform(-0.075, 0.075)
            root = v3(0, 0, z + rng.uniform(-0.009, 0.009))
            tip = root + v3(r * np.cos(a), r * np.sin(a), rng.uniform(0.044, 0.074)) * rng.uniform(
                0.86, 1.04
            )
            yield root, tip


def solids():
    base = lathe([(59, 0), (74, 23), (61, 71), (32, 88)])
    base["vertices"][:, 2] -= COM
    yield dict(type="mesh", vertices=base["vertices"].tolist(), faces=base["faces"].tolist())
    trunk = box(v3(0, 0, 0.07), v3(0, 0, 0.52), 0.010)
    trunk["p"][2] -= COM
    yield trunk
    for segments, radius in [(branches(), 0.009), (boughs(), 0.004)]:
        for a, b in segments:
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
    v = np.vstack([np.stack([r * np.cos(angle), r * np.sin(angle), np.full(n, z)], 1) for z, r in profile])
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
    # Pleats gather around the cord and open again above the tie.
    cloth = (0.49, 0.266, 0.119)
    twine = (0.32, 0.158, 0.055)
    profile = [
        (0, 0),
        (0, 0.055),
        (0.004, 0.063),
        (0.014, 0.069),
        (0.028, 0.071),
        (0.044, 0.069),
        (0.061, 0.059),
        (0.074, 0.045),
        (0.082, 0.029),
        (0.085, 0.025),
        (0.091, 0.033),
        (0.096, 0.049),
        (0.093, 0.052),
        (0.091, 0.048),
        (0.087, 0.027),
        (0.083, 0.011),
    ]
    v, faces = ring(profile, 112)
    theta = np.arctan2(v[:, 1], v[:, 0])
    z = v[:, 2].copy()
    fold = theta + 0.14 * np.sin(23 * z + theta * 3)
    seam = np.maximum(0, np.sin(7 * fold + np.sin(3 * theta))) ** 4
    cuff = np.clip((z - 0.086) / 0.009, 0, 1)
    v[:, :2] *= (
        1
        + 0.04 * np.sin(5 * fold)
        + 0.036 * np.cos(11 * fold)
        - 0.21 * seam * np.minimum(1, z / 0.068)
        + cuff * 0.15 * np.sin(3 * theta)
    )[:, None]
    v[:, 2] += cuff * (0.005 * np.sin(6 * fold) - 0.026 * seam)
    add(cloth, (v, faces))
    for height in [0.082, 0.085]:
        add(twine, ring([(height - 0.002, 0.024), (height, 0.031), (height + 0.002, 0.026)], 48))
    stick(v3(0, 0, 0.075), v3(0, 0, 0.531), 0.012, brown)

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
        # Keep the lower face of each magnet free of foliage.
        if lift:
            tip[:, 2] = np.maximum(tip[:, 2], root[:, 2] - radius * (1 - 0.58 * t[:, 0]))
        width = 0.00138 * (side + rng.uniform(-0.66, 0.66, (n, 1)) * radial)
        v = np.stack((root - width, root + width, tip + width * 0.72, tip - width * 0.72), 1)
        visible = tip[:, 2] > 0.116
        v = v[visible]
        for c, part in zip(PINE, np.array_split(v[rng.permutation(len(v))], len(PINE))):
            ids = np.arange(len(part))[:, None] * 4
            add(c, (part.reshape(-1, 3), np.vstack((ids + [0, 1, 2], ids + [2, 3, 0]))))

    for a, b in branches():
        a, b = np.array(a), np.array(b)
        stick(a, b, 0.008, brown)
        brush(a, b, 0.04 - 0.019 * a[2], 9300, rng.uniform(0.021, 0.035))
    for root, tip in boughs():
        height = root[2]
        # Short understory on the lowest wires and near the leader.
        if height < 0.11:
            stick(root, tip, 0.004, PINE[3])
            brush(root + 0.46 * (tip - root), tip, 0.017, 4100, 0.02)
        elif height > 0.475:
            stick(root, tip, 0.004, PINE[3])
            brush(root, root + (tip - root) * 0.91, 0.018, 5200)
        elif 0.19 < height < 0.24 or 0.34 < height < 0.38:
            brush(root, tip, 0.033, 8400, 0.014)
        else:
            brush(root, tip, 0.026, 5400)
    # Upright inner sprays between the three load-bearing tiers.
    for sign in (-1, 1):
        brush(v3(0, 0, 0.142), v3(sign * 0.175, -0.087, 0.224), 0.036, 8350, 0.029)
        brush(v3(0, 0, 0.291), v3(sign * 0.119, -0.114, 0.387), 0.032, 8100, 0.04)
        for y in (-0.085, 0.070):
            brush(v3(0, 0, 0.29), v3(sign * 0.143, y, 0.36), 0.031, 8200, 0.021)
    for j in range(9):
        az = (j + 0.25) * 2 * np.pi / 9
        u = v3(np.cos(az), np.sin(az), 0)
        brush(v3(0, 0, 0.298), u * 0.078 + [0, 0, 0.391], 0.032, 7650)
    brush(v3(0, 0, 0.148), v3(0, 0, 0.472), 0.048, 7900)
    brush(v3(0, 0, 0.452), v3(0, 0, 0.608), 0.035, 12900)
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

    return trimesh.util.concatenate([trimesh.Trimesh(v, f, process=False) for _, v, f in batches()])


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
        S.MaterialBindingAPI.Apply(z.GetPrim()).Bind(material(u, path + "Paint", tuple(map(float, c))))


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
