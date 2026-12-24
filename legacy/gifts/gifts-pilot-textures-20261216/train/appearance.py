"""Alternative virtual set for transfer tests. Rendered materials, not image overlays.
Copied only into an isolated rendering tree by prepare_variants.py.
"""

import numpy as np
import zlib


def random_for(s):
    # A deterministic per-prop random stream shared by mask and RGB renderers.
    key = str(s.get("name")) + str(s["form"]) + str(list(map(float, s["size"])))
    if s["form"] == "tree":
        key += str(list(np.round(np.asarray(s["pose"])[:2, 3], 4)))
    return np.random.default_rng(zlib.crc32(key.encode()))


def tree_geometry(s, mesh, ball):
    from .festive import COM, circle

    rng = random_for(s)
    bottom = rng.uniform(0.110, 0.151) - COM
    top = rng.uniform(0.40, 0.575) - COM
    rad = rng.uniform(0.167, 0.221)
    base = rng.uniform(0.028, 0.047)
    n = int(rng.integers(4, 7))
    trunk = circle(base, 28)
    mesh(
        "Stand",
        [
            [[*a, -COM], [*b, -COM], [*b, bottom + 0.08], [*a, bottom + 0.08]]
            for a, b in zip(trunk, np.roll(trunk, -1, axis=0))
        ],
        (0.11, 0.044, 0.014),
    )
    count = 48
    amt = rng.uniform(0.02, 0.17)
    tint = np.array([rng.uniform(0.007, 0.08), rng.uniform(0.075, 0.31), rng.uniform(0.01, 0.10)])
    L = top - bottom
    for j in range(n):
        a = np.arange(count) * 2 * np.pi / count + rng.uniform(0, 2 * np.pi)
        u = j / (n - 0.04)
        r = rad * (1 - 0.84 * u)
        f = rng.uniform(1 - amt, 1 + amt, count)
        h = bottom + u * L
        z = h + rng.uniform(0, 0.022, count)
        x = np.cos(a)
        y = np.sin(a)
        rim = np.c_[r * f * x, r * f * y, z]
        neck = np.c_[r * 0.13 * x, r * 0.13 * y, z * 0.05 + min(h + 1.85 * L / n, top) * 0.95]
        faces = []
        for i in range(count):
            a0 = rim[i - 1]
            a1 = rim[i]
            b0 = neck[i - 1]
            b1 = neck[i]
            faces += [[a0, a1, b0], [b0, a1, b1], [[0, 0, h + 0.035], a1, a0]]
            if rng.random() < 0.105:
                ball(
                    "Ornament%d_%d" % (j, i),
                    0.86 * a0 + 0.14 * b0,
                    rng.uniform(0.006, 0.012),
                    bool(i % 2),
                )
        mesh("Whorl%d" % j, faces, tuple(float(x) for x in tint * rng.uniform(0.72, 1.25)))
    if rng.random() < 0.6:
        ball("Peak", (0, 0, top), 0.014, True)


def geometry(s, mesh, ball, original):
    from .festive import parts, outline

    f = s["form"]
    if f == "tree":
        return tree_geometry(s, mesh, ball)
    if f == "ring":
        return original(s, mesh, ball)
    rng = random_for(s)
    size = tuple(s["size"])
    p = outline(f, size)
    h = size[2] / 2
    # Independent opaque paper, including desaturated, dark and neutral boxes.
    base = rng.uniform(0.12, 1.0, 3) ** 2
    if rng.random() < 0.29:
        base[:] = rng.uniform(0.04, 0.96)
    if rng.random() < 0.13:
        base = np.array([0.78, 0.013, 0.025])

    def rgb(x):
        return tuple(float(i) for i in np.clip(x, 0.002, 0.985))

    def caps(z):
        return [
            [[*b[0], z], [*b[k], z], [*b[k + 1], z]]
            for b in parts(f, size)
            for k in range(1, len(b) - 1)
        ]

    def sides(a, b):
        return [[[*m, a], [*n, a], [*n, b], [*m, b]] for m, n in zip(p, np.roll(p, -1, axis=0))]

    mesh("Top", caps(h), rgb(base))
    top = h if rng.random() < 0.67 else h - rng.uniform(0.001, 0.007)
    if top < h:
        mesh("Lid", sides(top, h), rgb(rng.uniform(0.16, 1, 3) ** 2))
    mesh("Body", sides(-h, top) + caps(-h), rgb(base * rng.uniform(0.49, 1.18)))


def label_mesh(s):
    # Points of actual training meshes for silhouette supervision.
    seq = []

    def mesh(name, faces, color, *rest):
        for p in faces:
            for i in range(1, len(p) - 1):
                seq.append([p[0], p[i], p[i + 1]])

    tree_geometry(s, mesh, lambda *x: None)
    return np.round(np.asarray(seq), 5)
