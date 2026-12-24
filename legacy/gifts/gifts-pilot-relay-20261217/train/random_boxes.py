"""Sample dimensions, poses and surface parameters independently, in SI."""

import numpy as np
from sorbonne_control.layout import FLOOR, INV, disjoint, pose, target_gap, polygons
from sorbonne.festive import COM, volume, outline


def size(r, mode):
    if mode == "transfer":
        # Easy to fit between the fingers. Do not require simulated pushing.
        length = r.uniform(0.050, 0.149)
        width = r.uniform(max(0.035, 0.42 * length), min(0.103, length))
        h = r.uniform(0.021, min(0.080, width * 1.47))
    elif mode == "extrapolate":
        if r.random() < 0.48:
            length = r.uniform(0.020, 0.038)
            width = r.uniform(0.013, 0.019)
            h = r.uniform(0.007, 0.042)
        else:
            length = r.uniform(0.245, 0.297)
            width = r.uniform(0.067, 0.179)
            h = r.uniform(0.018, 0.181)
    else:
        # Continuous, broad sizes in a finite work volume. No catalogue lookup.
        u = r.random()
        if u < 0.25:
            length = r.uniform(0.024, 0.071)
        elif u < 0.47:
            length = r.uniform(0.136, 0.240)
        else:
            length = r.uniform(0.055, 0.157)
        width = r.uniform(max(0.018, 0.23 * length), min(0.176, length))
        if r.random() < 0.13:
            width = min(0.176, length * r.choice([1.0, r.uniform(0.97, 1.0)]))
        h = r.uniform(0.010, min(0.158, 2.1 * width))
        if r.random() < 0.47:
            h = r.uniform(0.016, min(0.093, 1.34 * width))
    return [float(length), float(width), float(h)]


def goal(seed, variant):
    r = np.random.default_rng([33774, seed])
    mode = "tree" if seed % 2 else "ring"
    xy = r.uniform(FLOOR[:2] + [0.213, 0.21], FLOOR[2:] - [0.213, 0.21])
    if mode == "tree" and r.random() < 0.65:
        xy = r.uniform([-0.21, -0.089], [0.21, -0.036])
    z = COM + 0.00015 if mode == "tree" else 0.0
    prop = dict(
        kind="festive",
        form=mode,
        name=mode,
        fixed=mode == "ring",
        mass=0.75 if mode == "tree" else 0.03,
        size=[0.4, 0.4, 0.52 if mode == "tree" else 0.002],
        pose=pose(*xy, z),
    )
    if mode == "tree":
        prop["friction"] = 1.05
        if variant:
            prop["pattern"] = {"tree": True}
    return prop


def objects(seed, lib, mode, count=0):
    r = np.random.default_rng([73317, seed])
    if not count:
        count = int(r.integers(3, 12)) if r.random() > 0.115 else int(r.integers(1, 4))
    if lib.split == "blank":
        count = 0
    out = []
    for i in range(count):
        dims = size(r, mode)
        f = "box"
        if mode == "varied" and r.random() < 0.11:
            f = str(r.choice(["round", "star", "oval", "hex", "fir", "heart"]))
            if f == "round":
                dims[0] = dims[1]
            if f in ("star", "fir", "heart", "hex", "oval"):
                dims[1] = dims[0] * r.uniform(0.70, 1.0)
                dims[2] = min(0.097, dims[2])
        rho = float(r.uniform(90, 218))
        pat = lib.albedo(seed, i)
        out.append(
            dict(
                kind="festive",
                form=f,
                size=dims,
                name=f"gift{i + 1}",
                ribbon=None,
                mass=rho * volume(f, dims),
                density=rho,
                friction=float(r.uniform(0.60, 0.77)),
                pattern=pat,
            )
        )
    out.append(goal(seed, mode == "varied" and (seed // 2) % 3 == 1))
    return out


def place(items, seed, j, mode):
    r = np.random.default_rng([112749, seed, j])
    origin = (INV @ items[-1]["pose"])[:2, 3]
    low, high = FLOOR[:2] + 0.003, FLOOR[2:] - 0.003
    ordered = sorted(items[:-1], key=lambda x: -np.prod(x["size"][:2]))
    for _ in range(8):
        occupied = []
        previous = []
        for i, s in enumerate(ordered):
            length, width, h = s["size"]
            nearby = i > 0 and r.random() < 0.33 and mode != "transfer"
            inside = mode == "varied" and j > 0 and r.random() < 0.20
            for trial in range(220 if nearby else 170):
                if nearby and trial < 20:
                    first, c, a = previous[r.integers(len(previous))]
                    extra = r.uniform(0.001, 0.027)
                    dirs = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                    idx = int(r.integers(2))
                    sep = (s["size"][idx] + first["size"][idx]) / 2 + extra
                    x, y = (
                        c
                        + r.choice([-1.0, 1.0]) * sep * dirs[idx]
                        + r.uniform(-width / 2, width / 2) * dirs[1 - idx]
                    )
                    yaw = a + r.uniform(-0.06, 0.06)
                elif inside and trial < 40:
                    x, y = origin + r.uniform(-0.130, 0.130, 2)
                    yaw = r.uniform(-np.pi, np.pi)
                    if items[-1]["form"] == "tree" and (
                        h > 0.105 or np.linalg.norm([x, y] - origin) < 0.05 + np.hypot(length, width) / 2
                    ):
                        continue
                else:
                    x, y = r.uniform(low, high)
                    yaw = r.uniform(-np.pi, np.pi)
                    if target_gap(s, (x, y, yaw), origin) < 0.002:
                        continue
                ps = polygons(s, (x, y, yaw))
                if any(np.any(p.min(0) < low) or np.any(p.max(0) > high) for p in ps) or any(
                    not disjoint(p, q) for p in ps for q in occupied
                ):
                    continue
                s["pose"] = pose(x, y, h / 2 + 0.00015, yaw)
                previous.append((s, np.array([x, y]), yaw))
                occupied.extend(ps)
                break
            else:
                break
        else:
            return
    # Rare dense scenes that have no room are reduced before rendering.
    if len(items) <= 2:
        raise ValueError((seed, j))
    items.remove(ordered[-1])
    place(items, seed, j, mode)


def label(items):
    out = []
    for s in items:
        T = INV @ s["pose"]
        name = s["form"]
        poly = None
        if name not in ("tree", "ring"):
            poly = outline(name, tuple(s["size"])) @ T[:2, :2].T + T[:2, 3]
        p = s.get("pattern", {})
        out.append(
            dict(
                form=name,
                xyz=T[:3, 3],
                yaw=float(np.arctan2(T[1, 0], T[0, 0])),
                size=s["size"],
                poly=poly,
                material=p.get("material"),
                texture=p.get("source"),
                sides=p.get("sides"),
            )
        )
    return out
