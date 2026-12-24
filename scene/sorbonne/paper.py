"""Geometry shared by the RTX scene and the Twin foreground mask. Neither paper nor decorations participate in collisions."""

import numpy as np
from .festive import circle, outline, parts, DESIGNS
from .paths import ROOT


def material(u, path, color, texture=None):
    from pxr import UsdShade as S, Sdf, Gf

    mat = S.Material.Define(u, path)
    F = Sdf.ValueTypeNames

    def shader(child, name):
        node = S.Shader.Define(u, path + "/" + child)
        node.CreateIdAttr(name)
        return node

    p = shader("Surface", "UsdPreviewSurface")
    p.CreateInput("roughness", F.Float).Set(0.52)
    p.CreateInput("metallic", F.Float).Set(0.08)
    diffuse = p.CreateInput("diffuseColor", F.Color3f)
    diffuse.Set(Gf.Vec3f(*color))
    if texture:
        image_path = ROOT / "paper" / texture
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        reader = shader("UV", "UsdPrimvarReader_float2")
        reader.CreateInput("varname", F.Token).Set("st")
        image = shader("Paper", "UsdUVTexture")
        image.CreateInput("file", F.Asset).Set(
            Sdf.AssetPath(str(ROOT / "paper" / texture))
        )
        image.CreateInput("sourceColorSpace", F.Token).Set("sRGB")
        image.CreateInput("st", F.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        image.CreateOutput("rgb", F.Float3)
        diffuse.ConnectToSource(image.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(p.ConnectableAPI(), "surface")
    return mat


def draw(u, root, s):
    if s["form"] == "tree":
        from .winter_fir import draw as draw_tree

        return draw_tree(u, root)

    from pxr import UsdGeom as G, UsdShade as S, Sdf, Gf, Vt

    def mesh(name, faces, color, tex=None, uv=None):
        z = G.Mesh.Define(u, root + "/" + name)
        v = np.vstack(faces).astype("f")
        z.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        z.CreateFaceVertexCountsAttr([len(face) for face in faces])
        z.CreateFaceVertexIndicesAttr(list(range(len(v))))
        z.CreateSubdivisionSchemeAttr("none")
        z.CreateDoubleSidedAttr(True)
        z.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if uv is not None:
            st = G.PrimvarsAPI(z).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype="f", order="C")))
        S.MaterialBindingAPI.Apply(z.GetPrim()).Bind(
            material(u, root + "/" + name + "Mat", color, tex)
        )

    geometry(s, mesh)


def surface(s):
    """Triangulate the visual surfaces without importing Kit into the EGL worker."""
    if s["form"] == "tree":
        from .winter_fir import surface as tree_surface

        return tree_surface()
    import trimesh

    parts = []

    def mesh(name, faces, color, tex=None, uv=None):
        for face in faces:
            for j in range(1, len(face) - 1):
                parts.append([face[0], face[j], face[j + 1]])

    geometry(s, mesh)
    return trimesh.Trimesh(
        vertices=np.asarray(parts).reshape(-1, 3),
        faces=np.arange(3 * len(parts)).reshape(-1, 3),
        process=False,
    )


def records(s):
    """Return textured triangle records for the native MuJoCo renderer."""
    out = []

    def mesh(name, faces, color, tex=None, uv=None):
        vertices = []
        coords = []
        offset = 0
        for face in faces:
            face = np.asarray(face, dtype="f")
            face_uv = None if uv is None else np.asarray(uv[offset:offset + len(face)], dtype="f")
            for j in range(1, len(face) - 1):
                vertices.extend((face[0], face[j], face[j + 1]))
                if face_uv is not None:
                    coords.extend((face_uv[0], face_uv[j], face_uv[j + 1]))
            offset += len(face)
        v = np.asarray(vertices, dtype="f")
        a = v.reshape(-1, 3, 3)
        n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        normals = np.repeat(n, 3, axis=0)
        st = np.asarray(coords, dtype="f") if coords else np.zeros((len(v), 2), dtype="f")
        out.append(dict(
            data=np.column_stack([v, normals, st]).astype("f"),
            path="/Props/" + s["name"] + "/" + name,
            owner=s["name"], material="prop", diffuse=color, rough=0.52,
            metal=0.08, tex=str(ROOT / "paper" / tex) if tex else None,
        ))

    geometry(s, mesh)
    return out

def wrap_texture(s):
    style = "plain" if s["ribbon"] is None else s["ribbon"]
    name = s.get("form")
    prefix = name if name in DESIGNS else s["pattern"]
    return f"{prefix}-{style}.png"


def geometry(s, mesh):
    def prism(p, low, high):
        f = []
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            f.extend(
                [
                    [[*a, low], [*b, low], [*b, high], [*a, high]],
                    [[0, 0, high], [*a, high], [*b, high]],
                    [[0, 0, low], [*b, low], [*a, low]],
                ]
            )
        return f

    f = s["form"]
    if f in DESIGNS:
        designed_box(s, mesh)
    elif f == "ring":
        pts = circle(1, 128)
        faces = []
        for a, b in zip(pts, np.roll(pts, -1, axis=0)):
            for r, z, r2, z2 in (
                (0.2, 0, 0.2, 0.002),
                (0.2, 0.002, 0.19, 0.002),
                (0.19, 0.002, 0.19, 0),
                (0.19, 0, 0.2, 0),
            ):
                faces.append(
                    [[*(r * a), z], [*(r * b), z], [*(r2 * b), z2], [*(r2 * a), z2]]
                )
        mesh("Border", faces, (0.9, 0.012, 0.015))
    else:
        p = outline(f, tuple(s["size"]))
        x, y, h = s["size"]
        faces = prism(p, -h / 2, h / 2)
        uv = []
        for face in faces:
            a = np.asarray(face)
            if len(face) == 4:
                # Continue the ribbon over both pairs of opposing faces.
                axis = np.argmax(np.abs(a[1, :2] - a[0, :2]))
                uv.extend(0.5 + a[:, [axis, 2]] / [s["size"][axis], h])
            else:
                uv.extend(0.5 + a[:, :2] / [x, y])
        mesh("Wrap", faces, (0.65, 0.12, 0.08), wrap_texture(s), uv)


# New lids use the same artwork as the packaging study. Layout, collisions
# and RGB masks all use the same origin and outline. Dimensions are in metres.
PALETTE = {
    "fold": (0.007, 0.094, 0.127),
    "window": (0.46, 0.036, 0.035),
    "hex": (0.021, 0.099, 0.061),
    "oval": (0.024, 0.066, 0.237),
    "fir": (0.006, 0.175, 0.075),
    "star": (0.41, 0.015, 0.041),
}


def designed_box(s, mesh):
    form = s["form"]
    size = tuple(s["size"])
    w, d, h = size
    low, high = -h / 2, h / 2
    p = outline(form, size)
    pieces = parts(form, size)
    color = PALETTE[form]
    gold = (0.83, 0.53, 0.14)
    origin = (p.min(axis=0) + p.max(axis=0)) / 2

    def sides(points, z0, z1):
        return [
            [[*a, z0], [*b, z0], [*b, z1], [*a, z1]]
            for a, b in zip(points, np.roll(points, -1, axis=0))
        ]

    def cap(z):
        return [
            [[*(q[0]), z], [*q[i], z], [*q[i + 1], z]]
            for q in pieces
            for i in range(1, len(q) - 1)
        ]

    def painted(name, faces):
        xy = np.vstack(faces)[:, :2]
        mesh(name, faces, color, wrap_texture(s), 0.5 + (xy - origin) / [w, d])

    # Sidewalls and gold seams, with the bands continuing over straight sides.
    lines = [
        (low, low + 0.0012),
        (low + 0.0012, high - 0.006),
        (high - 0.006, high - 0.0046),
        (high - 0.0046, high),
    ]
    walls = sides(p, *lines[1]) + sides(p, *lines[3])
    if s["ribbon"] is not None and form in ("fold", "window"):
        uv = []
        for face in walls:
            xy = np.asarray(face)
            main = np.argmax(abs(xy[1, :2] - xy[0, :2]))
            u = 0.5 + xy[:, main] / size[main]
            uv.extend(np.column_stack((u, 0.05 + 0.23 * (xy[:, 2] - low) / h)))
        mesh("Sides", walls, color, wrap_texture(s), uv)
    else:
        mesh("Sides", walls, color)
    mesh("Gold", sides(p, *lines[0]) + sides(p, *lines[2]), gold)
    mesh("Base", [f[::-1] for f in cap(low)], color)
    if form != "window":
        painted("Lid", cap(high))
        return
    # Flat acetate window. The recess and chocolates are visual geometry
    # below the flush cover, inside a single box collider.
    axis = circle(1, 64)
    inner = axis * 0.35 * w
    outer = axis / np.max(abs(axis), axis=1, keepdims=True) * w / 2

    def annulus(a, b, z):
        return [
            [[*a[j - 1], z], [*b[j - 1], z], [*b[j], z], [*a[j], z]]
            for j in range(len(a))
        ]

    painted("Frame", annulus(inner, outer, high))
    mesh("Inner", sides(inner, high - 0.010, high), gold)
    mesh(
        "Tray",
        [
            [[0, 0, high - 0.010], [*a, high - 0.010], [*b, high - 0.010]]
            for a, b in zip(inner, np.roll(inner, -1, axis=0))
        ],
        (0.047, 0.014, 0.01),
    )
    for j, center in enumerate(np.vstack([np.zeros((1, 2)), circle(w * 0.219, 6)])):
        a = circle(0.100 * w, 24) + center
        b = circle(0.074 * w, 24) + center
        z = high - 0.0022
        faces = sides(a, high - 0.010, z - 0.003)
        for i in range(len(a)):
            faces.extend(
                [
                    [
                        [*a[i - 1], z - 0.003],
                        [*a[i], z - 0.003],
                        [*b[i], z],
                        [*b[i - 1], z],
                    ],
                    [[*b[i - 1], z], [*b[i], z], [*center, z + 0.001]],
                ]
            )
        mesh(
            f"Chocolate{j}",
            faces,
            [(0.085, 0.021, 0.011), (0.84, 0.50, 0.22), (0.36, 0.106, 0.040)][j % 3],
        )
    # Strips on top of the transparent portion. Use the actual wrapper UVs
    # so that these join the same pattern on the surrounding lid.
    if s["ribbon"] is not None:
        a = 0.054 * w
        r = 0.35 * w
        for i in (0, 1):
            xy = np.array([[-r, -a], [r, -a], [r, a], [-r, a]])[
                :, :: (1 if i == 0 else -1)
            ]
            painted(
                f"Tape{i}",
                [np.column_stack((xy, np.full(4, high + 0.00004 * (i + 1))))],
            )
