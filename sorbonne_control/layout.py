"""Private, deterministic gift layouts. All lengths in metres except the demo JSON."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from sorbonne.model import table_pose, check_seed
from sorbonne.festive import outline, parts, DESIGNS, volume, COM, RADIUS, CLEARANCE
from sorbonne import inside_limits, winter_fir

TABLE = table_pose()
INV = np.linalg.inv(TABLE)
# Y points toward the robot. Opposite inner wall is at -0.295 m at crown height.
with np.errstate(all="ignore"):
    FLOOR = inside_limits(0.0)
    FAR_WALL = float(inside_limits(CLEARANCE)[1])
MARGIN = 0.0005  # numerical separation, smaller than a millimetre


def mode_for_seed(seed):
    return "tree" if check_seed(seed) % 2 else "ring"


def target_center(mode, seed):
    # Separate streams: retries, appearance and choice of density never move the goal.
    if mode not in ("tree", "ring"):
        raise ValueError(mode)
    stream = np.random.SeedSequence(
        check_seed(seed), spawn_key=(4 if mode == "tree" else 5,)
    )
    rng = np.random.default_rng(stream)
    if mode == "tree":
        dx, dy = rng.uniform([-0.1, 0.0], [0.1, 0.05])
        return np.array([dx, FAR_WALL + RADIUS + dy])
    return rng.uniform(FLOOR[:2] + RADIUS + 0.01, FLOOR[2:] - RADIUS - 0.01)


def distance(p, center):
    # Exact point-to-filled-polygon distance, including concave outlines.
    a = p - center
    b = np.roll(a, -1, axis=0)
    crossing = (a[:, 1] > 0) != (b[:, 1] > 0)
    left, right = a[crossing], b[crossing]
    if (
        np.count_nonzero(
            left[:, 0]
            - (right[:, 0] - left[:, 0]) * left[:, 1] / (right[:, 1] - left[:, 1])
            > 0
        )
        % 2
    ):
        return 0.0
    delta = b - a
    t = np.clip(-np.sum(a * delta, axis=1) / np.sum(delta * delta, axis=1), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * delta, axis=1)))


def target_gap(s, xyz, center):
    x, y, yaw = xyz
    if s["form"] == "round":
        return float(np.linalg.norm(center - [x, y]) - s["size"][0] / 2 - RADIUS)
    p = outline(s["form"], tuple(s["size"])) @ R.from_euler("z", yaw).as_matrix()[
        :2, :2
    ].T + [x, y]
    return distance(p, center) - RADIUS


DENSITY = (90.0, 340.0)
DEMO = json.loads(Path(__file__).with_name("demo.json").read_text())
CATALOG = ("flat", "small_flat", "long", "classic", "round", "heart", *DESIGNS)
PROFILE = "gifts-7-v1"


def design_size(form, rng):
    """SI dimensions around the packaging prototypes, with a short vertical axis."""
    u = rng.uniform
    if form == "fold":
        xyz = (u(0.105, 0.12), u(0.085, 0.105), u(0.036, 0.052))
    elif form == "window":
        a = u(0.1, 0.12)
        xyz = (a, a, u(0.028, 0.045))
    elif form == "hex":
        a = u(0.103, 0.12)
        xyz = (a, a * np.sqrt(3) / 2, u(0.028, 0.051))
    elif form == "oval":
        xyz = (u(0.105, 0.12), u(0.076, 0.094), u(0.032, 0.057))
    elif form == "fir":
        a = u(0.099, 0.12)
        xyz = (a * (0.097 / 0.103), a, u(0.03, 0.049))
    elif form == "star":
        a = u(0.10, 0.12)
        xyz = (a, a, u(0.03, 0.049))
    else:
        raise ValueError(form)
    return np.round(xyz, 4).tolist()


def selection(seed, count=7):
    # A separate stream keeps goal, position and appearance draws independent.
    rng = np.random.default_rng(
        np.random.SeedSequence(check_seed(seed), spawn_key=(7,))
    )
    return tuple(int(i) for i in rng.choice(len(CATALOG), count, replace=False))


def pose(x, y, z, yaw=0.0):
    t = table_pose(x, y, z)
    t[:3, :3] = t[:3, :3] @ R.from_euler("z", yaw).as_matrix()
    return t


def polygons(s, xyz):
    x, y, yaw = xyz
    rot = R.from_euler("z", yaw).as_matrix()[:2, :2].T
    return tuple(p @ rot + [x, y] for p in parts(s["form"], tuple(s["size"])))


def disjoint(a, b):
    # Separating axes for two convex footprints. The only allowance is contact skin.
    if np.any(a.max(0) + MARGIN < b.min(0)) or np.any(b.max(0) + MARGIN < a.min(0)):
        return True
    for p in (a, b):
        edges = np.roll(p, -1, axis=0) - p
        axes = np.array([-edges[:, 1], edges[:, 0]])
        pad = MARGIN * np.linalg.norm(axes, axis=0)
        u = np.einsum("ij,jk->ik", a, axes)
        v = np.einsum("ij,jk->ik", b, axes)
        if np.any((u.max(0) + pad < v.min(0)) | (v.max(0) + pad < u.min(0))):
            return True
    return False


def dims(j, r):
    # Only the long box can exceed 120 mm, on a single axis.
    u = r.uniform
    if j == 2:
        a, b, h = u(0.16, 0.19), u(0.07, 0.09), u(0.03, 0.06)
    elif j == 4:
        a = u(0.10, 0.12)
        b = a
        h = u(0.025, 0.081)
    elif j == 5:
        a = u(0.10, 0.12)
        b = a * u(0.80, 0.98)
        h = u(0.026, 0.048)
    elif j == 0:
        a, b, h = u(0.10, 0.12), u(0.08, 0.10), u(0.03, 0.05)
    elif j == 1:
        a, b, h = u(0.09, 0.12), u(0.07, 0.10), u(0.03, 0.05)
    else:
        a, b, h = u(0.05, 0.12), u(0.04, 0.09), u(0.025, 0.099)
    return np.round([a, b, h], 4).tolist()


def generate(mode=None, seed=0, density=DENSITY, demo=False, count=None):
    seed = check_seed(seed)
    if mode is None or mode == "gifts":
        mode = mode_for_seed(seed)
    if mode not in ("tree", "ring"):
        raise ValueError(mode)
    if count not in (5, 6, 7, None) or (demo and count == 7):
        raise ValueError(count)
    center = target_center(mode, seed)
    lo, hi = map(float, density)
    if not (0 < lo <= hi < np.inf):
        raise ValueError("Density bounds")
    a, b, c, d = [
        np.random.default_rng(i)
        for i in np.random.SeedSequence(check_seed(seed)).spawn(4)
    ]
    n = count or (6 if demo else 7)
    ids = [i for i in range(6) if i != 3 or n == 6] if demo else selection(seed, n)
    gifts = []
    occupied = []
    for j in ids:
        form = DEMO[j]["type"] if j < len(DEMO) else CATALOG[j]
        if demo:
            size = (np.array(DEMO[j]["size"]) * 0.01).tolist()
        elif form in DESIGNS:
            size = design_size(form, a)
        else:
            size = dims(j, a)
        s = dict(name=f"gift{len(gifts) + 1}", kind="festive", form=form, size=size)
        for trial in range(1024):
            if demo and seed == 0:
                x, y, w = DEMO[j][mode + "_start"]
                xyz = (x * 0.01, y * 0.01, np.deg2rad(w))
            else:
                xyz = (*b.uniform(FLOOR[:2], FLOOR[2:]), b.uniform(-np.pi, np.pi))
            parts = polygons(s, xyz)
            if (
                target_gap(s, xyz, center) < MARGIN
                or any(
                    (p.min(0) < FLOOR[:2] + MARGIN).any()
                    or (p.max(0) > FLOOR[2:] - MARGIN).any()
                    for p in parts
                )
                or any(not disjoint(p, q) for p in parts for q in occupied)
            ):
                if demo and seed == 0:
                    raise ValueError("Invalid reference layout")
                continue
            s["pose"] = pose(*xyz[:2], size[2] / 2 + 0.00025, xyz[2])
            occupied.extend(parts)
            gifts.append(s)
            break
        else:
            raise RuntimeError("No collision-free start found")
    # New independent stream: toggling a ribbon must not move a gift,
    # change its paper, or change the next gift's ribbon color.
    plain = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(6,))
    ).integers(2, size=len(gifts), dtype=np.uint8)
    patterns = d.permutation(8)
    for i, s in enumerate(gifts):
        rho = float(c.uniform(lo, hi))
        ribbon_color = int(d.integers(0, 5))
        s.update(
            mass=rho * volume(s["form"], s["size"]),
            density=rho,
            friction=float(c.uniform(0.58, 0.78)),
            pattern=int(patterns[i]),
            ribbon=None if plain[i] else ribbon_color,
        )
    prop = dict(
        kind="festive",
        form=mode,
        name=mode,
        fixed=mode == "ring",
        mass=0.75 if mode == "tree" else 0.03,
        size=list(winter_fir.extent()) if mode == "tree" else [0.4, 0.4, 0.002],
        pose=pose(*center, COM + 0.00015 if mode == "tree" else 0.0),
    )
    if mode == "tree":
        prop["friction"] = 1.05
    return gifts + [prop]
