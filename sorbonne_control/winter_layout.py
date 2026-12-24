"""Private seeded tasks. The participant never needs scene coordinates."""

import numpy as np
from scipy.spatial.transform import Rotation as R
from sorbonne.winter import HEADS, CAP, RIM, PIVOT, snow_geo, solids, DIAMETERS, COVER_MM, STAR_WIDTH, STAR_HEIGHT, CROWN_HEIGHT, HANGER_HALF_HEIGHT, FIR_OFFSET
from sorbonne.winter_visual import batches
from sorbonne.model import table_pose, shape_pose
from sorbonne import inside_limits, WALL_HEIGHT, winter_fir
from .layout import FLOOR
from functools import lru_cache

from sorbonne.noel import DESIGNS, THREAD_COLORS, linear

PALETTE = [list(linear(bytes.fromhex(row[0]))) for row in DESIGNS]


def prop(name, form, pos, size, mass=0.05, rot=None, fixed=False, color=None, **extra):
    t = table_pose(*pos)
    if rot is not None:
        t[:3, :3] = t[:3, :3] @ rot.as_matrix()
    return dict(
        kind="winter",
        name=name,
        form=form,
        pose=t.tolist(),
        size=list(size),
        mass=float(mass),
        fixed=fixed,
        color=color or [0.85, 0.88, 0.93],
        friction=0.62,
        winter=extra,
    )


# Keep red, burgundy and coral prints out of the non-reference pool.
OTHER_DESIGNS = (1, 2, 3, 5, 6, 8, 10, 11, 12, 14, 15)

# Offsets in mm from wire ends to cord pivots, in the unrotated fir.
# Fitted for clearance of the Ø80 shell, cup, neighbouring wires and table.
# All ties fit within the needle tuft. The wire geometry never changes.
TIES_MM = {
    0: (0, 0, 0), 1: (0, 0, 0), 2: (0, 0, 0), 3: (0, 0, 0),
    4: (0, 0, 0), 5: (0, 0, 0), 6: (0, 0, 0), 7: (-3, 7, 3),
    8: (0, 0, 0), 10: (-1, -8, 4), 12: (0, 0, 0), 14: (3, 9, 5),
    15: (2, 0, 2), 17: (1, 4, 2),
}


def branches(rng, m):
    tips = winter_fir.branches()
    sites = np.array([tips[i][1] + np.array(d)*.001 for i, d in TIES_MM.items()])
    sites += FIR_OFFSET - [0, 0, PIVOT]
    chosen = rng.choice(len(sites), m, replace=False)
    return np.array(list(TIES_MM))[chosen].tolist(), sites[chosen].tolist(), sites


def scatter(rng, radii, xmin, *, exclude=None):
    """Sample continuous table coordinates, keeping only disjoint footprints."""
    lo = np.array([xmin, FLOOR[1]])
    hi = FLOOR[2:]
    radii = np.asarray(radii)
    order = np.argsort(-radii)
    # Restart a crowded layout without changing its objects.
    while True:
        xy = np.empty((len(radii), 2))
        for j, i in enumerate(order):
            r = radii[i]
            choices = rng.uniform(lo+r, hi-r, (64,2))
            used = order[:j]
            delta = choices[:,None,:] - xy[used]
            valid = ((delta**2).sum(2) >= (r + radii[used])**2).all(1)
            if exclude is not None:
                centre, radius = exclude
                valid &= ((choices-centre)**2).sum(1) >= (radius+r)**2
            if not valid.any():
                break
            xy[i] = choices[valid.argmax()]
        else:
            return xy


@lru_cache(None)
def support_points(form):
    return vertices(snow_geo(form))


def vertices(shapes):
    """Vertices of the same contact solids the engines use, in part space."""
    points = []
    from itertools import product
    for g in shapes:
        t = shape_pose(g)
        if "vertices" in g:
            v = np.asarray(g["vertices"])
        else:
            half = np.asarray(g["size"]) / (2 if g["type"] == "box" else 1)
            v = np.array(list(product((-1, 1), repeat=3))) * half
        points.append(v @ t[:3,:3].T + t[:3,3])
    return np.vstack(points)


def rest_rotation(rng, radius):
    # Both the shell and the rim touch the table. Solve the tangent angle
    # using the two edges of the bevel, leaving azimuth and spin random.
    angles = []
    for rim, height in ((RIM, .00756), (.00628, CAP)):
        z = radius + height
        angles.append(np.arctan2(rim, z) + np.arccos(radius / np.hypot(z, rim)))
    yaw, roll = rng.uniform(-np.pi, np.pi, 2)
    return R.from_euler("ZYZ", [yaw, np.pi-max(angles), roll])


def ball_set(seed, n, diameter, rng):
    """Mix two reference sizes with other decorations in a repeatable random order.

    Explicit diameter is retained for single-size local geometry tests.
    A separate RNG keeps changes to finish independent of the branch generator.
    """
    ref = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(93,)))
    if diameter is not None:
        if diameter not in DIAMETERS:
            raise ValueError("diameter in 50:5:80")
        sizes = np.full(n, diameter)
    else:
        sizes = rng.choice([d for d in DIAMETERS if d not in (50, 80)], n)
        order = ref.permutation(n)
        big, small = map(int, ref.integers(1, 3, 2))
        if big + small > n:
            if ref.integers(2):
                big -= 1
            else:
                small -= 1
        sizes[order[:big]] = 80
        sizes[order[big:big + small]] = 50
    selected = {int(i): (0, True) for i in np.flatnonzero(sizes == 80)}
    # Draw without replacement. Only explicit single-diameter tests can
    # exhaust the five colours, in which case start a fresh shuffled batch.
    colors = []
    for i in np.flatnonzero(sizes == 50):
        if not colors:
            colors = ref.permutation(list(THREAD_COLORS)).tolist()
        selected[int(i)] = (colors.pop(), False)
    return sizes, selected


def generate(
    mode, seed, count=None, extra=None, diameter=None, cover=COVER_MM, colored=False
):
    rng = np.random.default_rng(seed)
    if mode == "snowmen":
        n = int(rng.integers(1, 6)) if count is None else count
        if not 1 <= n <= 5:
            raise ValueError("snowmen count 1..5")
        forms = [f for _ in range(n) for f in ("base", "scarf", str(rng.choice(HEADS)))]
        rotations = R.random(len(forms), random_state=rng)
        footprints = [np.linalg.norm(support_points(f),axis=1).max() for f in forms]
        centers = scatter(rng, footprints, FLOOR[0])
        result = []
        for i, (f, rot, xy) in enumerate(zip(forms, rotations, centers)):
            bottom = np.einsum("ij,j->i", support_points(f), rot.as_matrix()[2]).min()
            d, h, m = {
                "base": (0.081, 0.054, 0.042),
                "scarf": (0.074, 0.052, 0.027),
                "hat": (0.060, 0.058, 0.022),
                "earmuffs": (0.056, 0.043, 0.014),
                "pompom": (0.056, 0.061, 0.018),
            }[f]
            result.append(
                prop(
                    ["base", "body", "head"][i % 3] + str(i // 3),
                    f,
                    [*xy, -bottom + .0001],
                    (d, d, h), m, rot,
                    colored=colored,
                )
            )
        return result
    if mode != "ornaments":
        raise ValueError(mode)
    n = int(rng.integers(3, 11)) if count is None else count
    k = int(rng.integers(4)) if extra is None else extra
    if not 3 <= n <= 10 or k not in range(4) or not 0 <= cover <= 2:
        raise ValueError("ornaments count 3..10, extra 0..3, cover 0..2 mm")
    sizes, references = ball_set(seed, n, diameter, rng)
    radii = sizes * .0005
    ids, points, sites = branches(rng, n + k)
    yaw = R.from_euler("z", rng.uniform(-np.pi, np.pi)).as_matrix()
    up = yaw.T @ table_pose()[2, :3]
    tree = prop(
        "fir",
        "fir",
        [0, 0, 0],
        [0, 0, CROWN_HEIGHT],
        fixed=True,
        branch_ids=ids,
        sockets=points,
        hanger_centres=(sites + [0,0,PIVOT] - (PIVOT-HANGER_HALF_HEIGHT)*up).tolist(),
        cover_mm=float(cover),
    )
    # Loose pieces stay outside the rigid crown. For the tilted walls use
    # each side's actual extent at height, including the visible needles.
    rigid = vertices(solids(tree))
    footprint = np.linalg.norm(rigid[:,:2], axis=1).max()
    tree["size"][:2] = [2*footprint]*2
    slope = (inside_limits(WALL_HEIGHT)[2]-FLOOR[2]) / WALL_HEIGHT
    local = np.vstack([rigid, *(v for _, v, _ in batches(tree))])
    crown = np.einsum("ij,kj->ki", yaw, local)
    largest = max(radii)
    mounted = (np.asarray(points) + [0,0,PIVOT] - (PIVOT+largest+CAP)*up) @ yaw.T
    room = largest*np.hypot(1.,slope) - slope*mounted[:,2,None]
    lo = np.maximum(FLOOR[:2] - (crown[:,:2] + slope*crown[:,2:]).min(0),
                    (FLOOR[:2]-mounted[:,:2]+room).max(0))
    hi = np.minimum(FLOOR[2:] - (crown[:,:2] - slope*crown[:,2:]).max(0),
                    (FLOOR[2:]-mounted[:,:2]-room).min(0))
    lo[0], hi[0] = max(lo[0], -.20), min(hi[0], .20)
    centre = rng.uniform(lo, hi)
    pose = table_pose(*centre, 0)
    pose[:3, :3] = pose[:3, :3] @ yaw
    tree["pose"] = pose.tolist()
    # The leader is a distinct fixed contact body at the tree origin.
    leader = prop("leader", "leader", [0,0,0], [.026,.026,CROWN_HEIGHT], fixed=True)
    leader["pose"] = tree["pose"]
    # Loose objects may occupy either side of the tree.
    bounds = np.hypot(radii+CAP, RIM)
    xy = scatter(rng, [np.hypot(STAR_WIDTH/2, .002), *bounds], FLOOR[0],
                 exclude=(centre, footprint))
    star = prop("star", "topper", [*xy[0], .0001],
                [STAR_WIDTH, .042, STAR_HEIGHT], .038,
                R.from_euler("z", rng.uniform(-np.pi, np.pi)))
    result = [tree, leader]
    design_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(92,)))
    for i, (center, r) in enumerate(zip(xy[1:], radii)):
        design = int(design_rng.choice(OTHER_DESIGNS))
        # A smooth and a patterned finish for each base colour.
        patterned = bool(design_rng.integers(2))
        color = PALETTE[design]
        white = False
        if i in references:
            design, white = references[i]
            patterned = design in THREAD_COLORS
            color = list(linear(THREAD_COLORS[design] if patterned else (232, 15, 44)))
        mass = .009 + .03 * (r / .045)**2
        mount_mass = .0023  # provisional lower cup, seat and disc, included in mass
        result.append(prop(
            "ball" + str(i), "ornament", [*center, r+.0001], [2*r]*3,
            mass, rest_rotation(rng, r), color=color, design=design,
            patterned=patterned, phase=float(design_rng.random()),
            offset=mount_mass*(r+CAP/2)/mass,
            **({"white_mount": True} if white else {}),
        ))
    for i, point in enumerate(points):
        # The short cord is tied to the branch tip. Initialise along world gravity.
        hanger = prop("noel" + str(i), "hanger", [0, 0, 0], [.018, .018, PIVOT],
                      .0031, index=i)
        face = np.eye(4)
        face[:3, 3] = (np.array(tree["pose"]) @ [*point, 1])[:3]
        face[:3, 3] += PIVOT * (np.array(tree["pose"])[:3, 2] - [0, 0, 1])
        hanger["pose"] = face.tolist()
        result.append(hanger)
    result.append(star)
    return result
