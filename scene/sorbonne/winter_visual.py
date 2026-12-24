"""Indexed mesh batches for RTX and the matching Twin foreground."""

from .winter import *
from collections import defaultdict

from .noel import PLASTIC, THREAD_COLORS
INK = (0.008, 0.012, 0.026)
WHITE = (0.9, 0.93, 0.96)
BRASS = (0.80, 0.475, 0.138)
CHAMPAGNE = (0.99, 0.795, 0.436)
CRYSTAL = (0.944, 0.935, 0.873)
LAMP = (1.0, 0.81, 0.43)
PINE = winter_fir.PINE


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


def sphere(r, n=20):
    return ring(
        [
            (r * np.sin(a), r * np.cos(a))
            for a in np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)
        ],
        n,
    )


NOEL = ROOT / "winter" / "noel"


@lru_cache(None)
def noel(part, radius=None):
    with np.load(NOEL / (part + ".npz")) as data:
        v, f = data['v'], data['f']
    if part == "B2-Seat":
        # Preserve the threaded end and change only the concave glue face.
        rho2 = (v[:, :2]**2).sum(1)
        def sag(r):
            return rho2 / (r + np.sqrt(r*r - rho2))
        v[:, 2] -= np.clip((-v[:, 2] - 7.36)/.52, 0, 1) * (sag(radius*1000) - sag(34.3))
    return v * .001, f


def bauble_uv(f, n=64):
    # Split the UV seam without splitting the corresponding surface normals.
    u = (f % n) / n
    u += (np.ptp(u,axis=1)[:,None] > .5) & (u == 0)
    return np.stack((u, (f // n) * (2/n)),axis=2).astype('f')


def _parts(s):
    batches = defaultdict(list)

    def add(col, mesh, p=0, rot=None, *, shell=False):
        v, f = mesh
        # A red shell may match its cap. Only the shell has spherical UVs.
        batches[shell, tuple(col)].append(((v if rot is None else np.einsum("ij,kj->ki", rot, v)) + p, f))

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

    f = s["form"]
    if f == "topper":
        # Pearly, open bell, matching the tapered bore in topper_solids.
        pearl = (0.96, 0.896, 0.76)
        add(pearl, ring([(0, .016), (0, .021), (.003, .021), (.055, .012),
                         (.059, .011), (.062, .006), (.074, .006), (.074, 0)], 48))
        add(pearl, ring([(.055, 0), (.055, .008), (0, .016)], 48))
        add(BRASS, ring([(.002, .021), (.003, .0213), (.004, .0208)], 48))
        add(BRASS, ring([(.053, .0123), (.056, .0124), (.057, .0118)], 48))
        contour = star_outline()
        center = v3(0, 0, STAR_CENTER)
        ends = np.column_stack((contour[:, 0], np.zeros(10), contour[:, 1]))

        def jewel(pos, rx, ry, rz, color, angle=0):
            # Flat triangular facets and a small table on each end.
            v, triangles = ring([(-1, 0), (-.79, .58), (-.18, 1),
                                 (.18, 1), (.79, .58), (1, 0)], 10)
            v = v[:, [0, 2, 1]] * [rx, ry, rz]
            add(color, (v, triangles[:, ::-1]), pos, R.from_euler("y", angle).as_matrix())

        def braid(a, b, r):
            stick(a, b, r, BRASS)
            for t in np.linspace(0, 1, 1 + int(np.linalg.norm(a-b) / .0034)):
                add(CHAMPAGNE, sphere(r*1.12, 8), a + t*(b-a))

        for j, end in enumerate(ends):
            nxt = ends[(j + 1) % 10]
            braid(end, nxt, .00175)
            for sign in (-1, 1):
                braid(center + [0, sign*.012, 0], end, .00135 if j % 2 else .00195)
            if j % 2:
                continue
            angle = j * np.pi / 5
            d = end - center
            side = v3(np.cos(angle), 0, -np.sin(angle))
            for sign in (-1, 1):
                jewel(center + .255*d + sign*.008*side, .005, .008, .0085,
                      CHAMPAGNE, angle + sign*.36)
                jewel(center + .485*d + sign*.010*side, .0084, .007, .0098,
                      CRYSTAL, angle + sign*.32)
                jewel(center + .685*d + sign*.006*side, .0047, .0045, .007,
                      CHAMPAGNE, angle - sign*.21)
                for t, z in [(.31, .009), (.58, .006)]:
                    add(LAMP, sphere(.0037, 14), center + t*d + [0, sign*z, 0])
        add(CRYSTAL, ring([(-.015, 0), (-.015, .0087), (-.012, .0115),
                           (.012, .0115), (.015, .0087), (.015, 0)], 16),
            center, R.from_euler("x", np.pi/2).as_matrix())
        for sign in (-1, 1):
            for a in np.arange(20) * np.pi / 10:
                add(BRASS, sphere(.0017, 10),
                    center + [.012*np.cos(a), sign*.010, .012*np.sin(a)])
    elif f == "ornament":
        r = s["size"][0] / 2
        spin = R.from_euler('z', s['winter']['phase'] * 2*np.pi).as_matrix()
        add(s["color"], sphere(r, 64), rot=spin, shell=True)
        mount = WHITE if s["winter"].get("white_mount", False) else PLASTIC
        for key in ("B1-Ball", "B2-Seat"):
            add(mount, noel(key, r if key == "B2-Seat" else None), [0, 0, r + CAP])
    elif f == "hanger":
        for key in ("A1-Tree", "A2-Eye", "Ring"):
            add(PLASTIC, noel(key))
        for side in (-.002, .002):
            stick([0, side, .01104], [0, 0, PIVOT], .00065, PLASTIC)
        stick([0, -.002, .01104], [0, .002, .01104], .00065, PLASTIC)
    elif f == "fir":
        shift = FIR_OFFSET + [0, 0, winter_fir.COM]
        for c, v, faces in winter_fir.batches():
            yield False, c, (v + shift).astype("f"), faces
        for a, b in clips(s):
            stick(a, b, CLIP_RADIUS, PLASTIC)
    elif f == "leader":
        profile = [(z, r) for r, z in leader_profile(s)]
        add(PINE[3], ring([(profile[0][0], 0), *profile, (profile[-1][0], 0)], 24))
    else:
        v, faces = snow(f)
        x, y, z = v[faces].mean(1).T * 1000
        col = np.zeros(len(x), int)
        if f in HEADS:
            col[(z > 25.7) if f != "earmuffs" else ((abs(x) > 21.8) | (z > 40))] = 1
            col[(y < -17) & (abs(x) < 4.3) & (z > 15) & (z < 23.3)] = 2
            col[
                (y < -17)
                & (abs(x) > 4)
                & (abs(x) < 11)
                & (z > 21.1)
                & (z < 27)
                & (np.hypot(x, y) > 20.85)
            ] = 3
            col[
                (y < -16)
                & (abs(x) < 12)
                & (z > 10)
                & (z < 17)
                & (x * x + y * y + (z - 19.4) ** 2 > 22**2)
            ] = 3
        elif f == "scarf":
            col[
                ((z >= 38) & (np.hypot(x, y) > 20))
                | (abs(x) > 28.9)
                | ((x > 7) & (y < -16) & (np.hypot(x, y) > 29) & (z > 16))
            ] = 1
            col[(abs(x) < 3.5) & (y < -26) & (y * y + (z - 25.5) ** 2 > 29**2)] = 3
        elif f == "base":
            col[(y < -34) & (y * y + x * x + (z - 24) ** 2 > 38.2**2)] = 4
        if not s["winter"].get("colored", False):
            col[:] = 0
        for i, c in enumerate(
            [
                WHITE,
                {
                    "hat": INK,
                    "pompom": (0.73, 0.035, 0.065),
                    "earmuffs": (0.006, 0.23, 0.34),
                }.get(f, (0.67, 0.016, 0.035)),
                (0.95, 0.21, 0.016),
                INK,
                (0.025, 0.29, 0.49),
            ]
        ):
            if (col == i).any():
                add(c, (v, faces[col == i]))
    for (shell, c), chunks in batches.items():
        off = 0
        vs = []
        fs = []
        for v, f in chunks:
            vs.append(v)
            fs.append(f + off)
            off += len(v)
        yield shell, c, np.vstack(vs).astype("f"), np.vstack(fs).astype("i")


def batches(s):
    """Untextured indexed geometry for bounds and surface queries."""
    for _, c, v, f in _parts(s):
        yield c, v, f


def _materials(s):
    """Use the same part boundaries, maps and face-varying UVs in both renderers."""
    for shell, c, v, f in _parts(s):
        texture = uv = None
        # Material name, roughness and metallic fraction. Only the shell is coated.
        finish = ("prop", .52, .08)
        threaded = shell and s["winter"].get("design") in THREAD_COLORS
        if shell and (threaded or s["winter"]["patterned"]):
            texture = str(NOEL / f"{s['winter']['design']:02d}.png")
            uv = bauble_uv(f).reshape(-1, 2)
            finish = ("Noel_threaded", .31, .22) if threaded else ("prop", .31, .15)
        yield c, v, f, texture, uv, finish


def raster_records(s):
    """One visual per material, with a common object ID for all parts."""
    import trimesh

    for i, (c, v, f, texture, uv, finish) in enumerate(_materials(s)):
        material, rough, metal = finish
        if s["form"] == "fir":
            data = winter_fir.raster_data(v, f)
        else:
            mesh = trimesh.Trimesh(v, f, process=False)
            xyz = v[f].reshape(-1, 3)
            normals = mesh.vertex_normals[f].reshape(-1, 3)
            if uv is None:
                uv = np.zeros((len(xyz), 2), dtype="f")
            data = np.column_stack([xyz, normals, uv]).astype("f")
        yield dict(
            data=data,
            path=f"/Props/{s['name']}/Part{i}", owner=s["name"],
            material=material, diffuse=c, tex=texture, rough=rough, metal=metal,
            two_sided=s["form"] == "fir" and c in PINE,
        )


def draw(u, root, s):
    from pxr import UsdGeom as G, UsdShade as S, Gf, Vt
    from .paper import material

    for i, (c, v, f, texture, uv, finish) in enumerate(_materials(s)):
        path = root + "/Part" + str(i)
        z = G.Mesh.Define(u, path)
        z.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        z.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")))
        z.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        z.CreateSubdivisionSchemeAttr("none")
        z.CreateDoubleSidedAttr(True)
        z.CreateDisplayColorAttr([Gf.Vec3f(*map(float, c))])
        if texture:
            from pxr import Sdf

            G.PrimvarsAPI(z).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            ).Set(Vt.Vec2fArray.FromNumpy(uv))
        paint = material(u, path + "Paint", tuple(map(float, c)), texture)
        if texture:
            _, rough, metal = finish
            shader = S.Shader.Get(u, path + "Paint/Surface")
            shader.GetInput("roughness").Set(rough)
            shader.GetInput("metallic").Set(metal)
        if s["form"] == "topper":
            from pxr import Sdf

            shader = S.Shader.Get(u, path + "Paint/Surface")
            shader.GetInput("roughness").Set(.18 if c in (CRYSTAL, BRASS) else .30)
            shader.GetInput("metallic").Set(.60 if c in (CHAMPAGNE, BRASS) else .08)
            if c == LAMP:
                shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(6.0, 3.4, 1.05)
                )
        S.MaterialBindingAPI.Apply(z.GetPrim()).Bind(paint)


def surface(s):
    import trimesh

    return trimesh.util.concatenate(
        [trimesh.Trimesh(v, f, process=False) for _, v, f in batches(s)]
    )
