"""Unfold actual 3D box faces for USD Preview Surface and the independent GL backend."""

import numpy as np
from .festive import outline, parts


def signed_surface(s, mesh, ball, reference):
    pat = s.get("pattern")
    if not isinstance(pat, dict):
        return reference(s, mesh, ball)
    if s["form"] == "tree":
        from .appearance import tree_geometry

        return tree_geometry(s, mesh, ball)
    if s["form"] == "ring":
        return reference(s, mesh, ball)
    dims = tuple(s["size"])
    w, d, h = dims
    p = outline(s["form"], dims)
    z = h / 2
    color = pat["shade"]
    texture = pat["atlas"]
    # Physical, shared length unit at all fold seams.
    span = np.array([w, d]) + 2 * h
    span[:] = span.max()

    def cap(height):
        return [
            [[*a[0], height], [*a[i], height], [*a[i + 1], height]]
            for a in parts(s["form"], dims)
            for i in range(1, len(a) - 1)
        ]

    mode = pat["sides"]
    lid = cap(z)
    extent = span if mode == "unfold" and len(p) == 4 else [w, d]
    mesh("Lid", lid, color, texture, 0.5 + np.vstack(lid)[:, :2] / extent)
    mesh("Base", [f[::-1] for f in cap(-z)], color)
    sides, uv = [], []
    for i, a in enumerate(p):
        b = p[(i + 1) % len(p)]
        wall = [[*a, -z], [*b, -z], [*b, z], [*a, z]]
        corners = np.array(wall)
        if len(p) == 4 and mode == "unfold":
            normal = np.array([b[1] - a[1], a[0] - b[0]])
            normal = normal / max(np.linalg.norm(normal), 1e-6)
            flat = corners[:, :2] + (z - corners[:, 2:]) * normal
            st = 0.5 + flat / span
        elif len(p) == 4:
            j = int(np.argmax(abs(a - b)))
            st = 0.5 + corners[:, [j, 2]] / [dims[j], h]
        else:
            st = [[i / len(p), 0.0], [(i + 1) / len(p), 0.0], [(i + 1) / len(p), 1.0], [i / len(p), 1.0]]
        sides.append(wall)
        uv.extend(st)
    if mode == "ink":
        mesh("Sides", sides, color)
    else:
        mesh("Sides", sides, color, texture, uv)


def raster_records(s):
    from .paper import geometry

    chunks = []
    pat = s.get("pattern") if isinstance(s.get("pattern"), dict) else {}

    def add(name, faces, color, tex=None, uv=None):
        from .paths import ROOT

        v = []
        u = []
        offset = 0
        for f in faces:
            for j in range(1, len(f) - 1):
                v.append([f[0], f[j], f[j + 1]])
                if uv is not None:
                    u.extend([uv[offset], uv[offset + j], uv[offset + j + 1]])
            offset += len(f)
        vertices = np.array(v)
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
        data = np.column_stack(
            [
                vertices.reshape(-1, 3),
                np.repeat(normals, 3, axis=0),
                np.array(u) if u else np.zeros((len(v) * 3, 2)),
            ]
        ).astype("f")
        chunks.append(
            dict(
                data=data,
                path="/Props/" + s["name"] + "/" + name,
                owner=s["name"],
                material="prop",
                diffuse=color,
                rough=pat.get("gloss", 0.52),
                metal=pat.get("metal", 0.08),
                tex=str(ROOT / "paper" / tex) if tex else None,
            )
        )

    def orb(name, center, radius, red=False):
        import trimesh

        triangles = trimesh.creation.icosphere(1, radius).triangles + center
        add(name, triangles, (0.87, 0.014, 0.035) if red else (0.9, 0.56, 0.06))

    geometry(s, add, orb)
    yield from chunks
