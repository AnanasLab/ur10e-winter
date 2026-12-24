"""Carry a present between the fingers all the way under the observed branches.
The two opposed contacts stay on vertical faces. Tilt only around their normal.
"""

from dataclasses import dataclass, replace
import time
import numpy as np
from geometry import rot, hull, wrap, bounds
from packing import Grip, Drop, overlap, source_grips, hand_space, tilted_grip, support_ok
from arm import axis_angle, HOME
from collision import swept_tree, payload_reason, neighbours
from plan import Motion, Plan, tree_route, rank_object


@dataclass
class Entry:
    g: Grip
    tilt: float
    sign: int
    yaw: float
    side: float
    src: np.ndarray
    motion: Motion
    lifted: np.ndarray = None


def direction(a):
    return np.array([np.cos(a), np.sin(a)])


def clone(m):
    new = Motion(m.arm, m.q, m.w, m.goal)
    new.seq = m.seq.copy()
    return new


def over_side(goal, xy):
    return np.array([goal.xy[0] + np.copysign(0.312, xy[0] - goal.xy[0]), 0.182])


def side_path(goal, xy):
    """Move out towards the robot before descending beside a broad crown."""
    if goal.canopy <= 0.213:
        return [(over_side(goal, xy), 0.339)]
    front = goal.xy[1] + goal.canopy + 0.076
    side = np.copysign(1.0, xy[0] - goal.xy[0])
    return [
        ([goal.xy[0] + 0.12 * side, front], 0.463),
        ([goal.xy[0] + 0.312 * side, front - 0.045], 0.335),
    ]


def approach(
    arm,
    q,
    w,
    obj,
    g,
    goal,
    others,
    pitch,
    sign,
    flip,
    detour,
    high=0.274,
    *,
    centered=False,
    route=0,
):
    if not centered and pitch > 0.211:
        g = tilted_grip(obj, g, pitch)
        if not g:
            return None, "tilted-span"
        if not hand_space(obj.xy + g.offset, g.yaw, g.width, g.extra, others):
            return None, "tilted-approach"
    if not centered and obj.kind == "box" and obj.height > 0.085 and obj.size[0] > 0.073:
        # Give the lower edge of the palm a further 9 mm at high pitch.
        # The rear section of each finger still covers most of the face.
        g = replace(g, height=max(g.height, obj.height - 0.023))
    if route and obj.kind == "contour":
        # The tilt correction can move the centre between two extrema.
        # Check the effective contact pair, after that correction.
        if np.linalg.norm(g.offset) > 0.006 and not g.recess:
            return None, "off-centre-contour"
    a = axis_angle(q) + wrap(g.yaw - axis_angle(q)) + flip * np.pi
    side = wrap(g.yaw - sign * np.pi / 2, 2 * np.pi)
    # Offset so the centre of the usable portion of a tilted pad is on the contact.
    bias = (
        0.0
        if centered
        else (g.height - 0.5 * (min(obj.height, g.height + 0.030) + g.height - 0.035))
        * np.tan(pitch)
    )
    src = obj.xy + g.offset + direction(side) * bias
    m = Motion(arm, q, w, goal)
    if detour:
        for xy, height in side_path(goal, src):
            m.cart("approach-side", xy, height, a, g.open)
    z = g.height + obj.support
    kw = dict(tilt=-pitch, side=side)
    near = np.min(np.linalg.norm(obj.poly - goal.xy, axis=1)) < goal.canopy + 0.046
    if route and near:
        from corridors import escape

        outward = escape(obj, goal, route)
        m.cart("above", src + outward, max(0.19, high), a, g.open, **kw)
        # Cross the target's leading corner above its lid when the
        # approach has a component parallel to the closing direction.
        crossing = abs(outward @ direction(a)) > (g.open - g.width) * 0.40
        over = max(z + 0.037, obj.support + obj.height + 0.052) if crossing else z + 0.037
        m.cart("approach", src + outward, over, a, g.width, g.open, nominal=g.open, **kw)
        if crossing:
            m.cart("approach", src, over, a, g.width, g.open, nominal=g.open, **kw)
    else:
        m.cart("above", src, max(high, 0.18) if route else high, a, g.open, **kw)
    m.cart("approach", src, z + 0.037, a, g.width, g.open, nominal=g.open, **kw)
    m.cart("pick", src, z, a, g.width, g.open, nominal=g.open, hold=0.055, **kw)
    if route and not m.reason:
        # Until closing, the gift itself is an obstacle too. A diagonal
        # entrance between the open fingers can sweep a corner sideways.
        obstacle = neighbours(q, g.open, m.seq, [obj])
        if obstacle:
            return None, "source:" + obstacle
    m.joint("grip", m.q, 0.0, g.width, 0.11)
    lifted = src
    radial = obj.xy - goal.xy
    if goal.mode == "tree" and (
        near if route else np.min(np.linalg.norm(obj.poly - goal.xy, axis=1)) < goal.canopy + 0.025
    ):
        # Lift clear of the table, then move out from under the nearest branch
        # before a vertical ascent. The full rigid payload is checked below.
        retreat = radial / np.maximum(np.linalg.norm(radial), 0.001) * 0.043
        # The table rail can be closer than the desired escape distance.
        retreat = np.clip(
            retreat,
            np.minimum(0.0, bounds[:2] - obj.poly.min(0) + 0.003),
            np.maximum(0.0, bounds[2:] - obj.poly.max(0) - 0.003),
        )
        if route:
            retreat = outward
        # A tall package may start partly under the lowest branches. The
        # first lift and the outward step share the *measured* headroom.
        # Leave at least 6 mm of lift and check the whole swept load below.
        space = goal.clearance - obj.support - obj.height - 0.015
        first = np.clip(space * 0.72, 0.006, 0.013)
        second = np.clip(space, first, 0.024)
        m.cart("lift", src, z + first, a, g.width, 0.0, **kw)
        m.cart("lift", src + retreat, z + second, a, g.width, 0.0, **kw)
        lifted = src + retreat
    m.cart("lift", lifted, high, a, g.width, 0.0, **kw)
    if m.reason:
        return None, m.reason
    collision = payload_reason(obj, m.seq, goal, others)
    if collision:
        return None, collision
    touched = swept_tree(q, min(0.14, w), m.seq, goal)
    if touched:
        return None, "canopy:" + touched
    obstacle = neighbours(q, w, m.seq, others)
    if obstacle:
        return None, obstacle
    return Entry(g, pitch, sign, a, side, src, m, lifted), ""


def sites(
    obj,
    g,
    goal,
    others,
    sign,
    tilt,
    flex=False,
    bases=(),
    oblique=False,
    dense=False,
    *,
    route=0,
    phase=0,
    edge_radius=None,
):
    # Use wide lower stations as a stable platform for a lighter second tier.
    # Distinguish the hand's entry corridor from the support under the object.
    side = g.yaw - sign * np.pi / 2
    preferred = np.deg2rad([-20, 24, 68, 112, 156, 200])
    angles = (
        np.r_[preferred, preferred + 0.136, preferred - 0.136]
        if not flex
        else np.deg2rad(np.arange(-35, 216, 6))
    )
    if dense:
        angles = np.deg2rad(np.arange(-35, 216, 1))
    r = 0.188 if goal.canopy > 0.213 else (0.185 if not flex else 0.186)
    if route:
        angles = np.deg2rad(np.arange(-36, 220, 9) + ((phase * 5) % 9))
        r = (0.187, 0.184, 0.18)[(phase // 2) % 3]
    out = []
    if edge_radius is not None:
        r = edge_radius
    nodes = [(a, r, None, 0.155 if not flex and i < 6 else 0.0) for i, a in enumerate(angles)]
    for base in bases:
        if base.support > 0.009 or base.height + obj.height + 0.012 > goal.clearance:
            continue
        delta = base.xy - goal.xy
        rad = np.linalg.norm(delta)
        if not 0.153 < rad < goal.radius - 0.005:
            continue
        a = np.arctan2(*delta[::-1])
        for da in (0.0, -0.039, 0.039) if flex else (0.0,):
            nodes.append((a + da, min(0.187, rad + 0.006), base, -0.215))
    # Vary wrist approach independently of the seat on the support.
    # At the back rail a sloping insertion can keep the wrist clear of the wall.
    offsets = (0.17, -0.17, 0.32, -0.32) if oblique else (0.0,)
    if route:
        angle = (0.15, 0.31, 0.49, 0.62)[phase % 4]
        offsets = (0.0, angle, -angle)
    for bearing, r, base, bonus, delta in (node + (delta,) for node in nodes for delta in offsets):
        alpha = bearing + delta
        d = direction(alpha)
        turn = wrap(alpha - side, 2 * np.pi)
        yaw = obj.yaw + turn
        at = goal.xy + r * direction(bearing)
        poly = obj.at(at, yaw)
        bottom = 0.0
        if base is not None:
            support = support_ok(obj, yaw, at, base)
            if support < 0.67:
                continue
            bottom = base.height
            bonus += 0.38 * (support - 0.78) - (0.085 if base.kind == "contour" else 0.0)
        extent = -np.min((poly - at) @ d)
        # The measured 3D profile can extend 40 mm beyond the fitted rim.
        # Lower the entire box outside that envelope before entering.
        lead = max(
            0.064,
            goal.canopy + extent + (0.066 if goal.canopy > 0.213 else 0.022) - r * np.cos(delta),
        )
        if route:
            # Lower adjacent to the local rim. The swept-volume test still
            # checks this actual path and all fingers on the way back.
            edge = min(goal.canopy, goal.edge(bearing))
            lead = max(0.056, edge + extent + 0.013 - r * np.cos(delta))
            if route % 3 == 1:
                # The loaded transfer is already below the measured rim.
                # Only the unloaded withdrawal has to reach the outer edge.
                lead = min(lead, 0.078)
        if obj.height + bottom + 0.012 > goal.clearance:
            continue
        corr = hull(np.concatenate([poly, poly + lead * d]))
        if np.any(corr < bounds[:2] + 0.001) or np.any(corr > bounds[2:] - 0.001):
            continue
        nearby = [
            o
            for o in others
            if o is not base
            and np.linalg.norm(o.xy - at) < 0.25
            and o.height + o.support > bottom - 0.002
        ]
        if any(overlap(corr, o.poly) > 1e-7 for o in nearby):
            continue
        offset = rot(turn) @ g.offset
        p = at + offset
        if not hand_space(p, g.yaw + turn, g.width, g.extra, nearby, bottom):
            continue
        if not hand_space(p + 0.045 * d, g.yaw + turn, g.width, g.extra, nearby, bottom):
            continue
        length = np.linalg.norm(obj.xy - at)
        score = (
            0.11 * abs(np.cos(alpha))
            - 0.085 * np.sin(alpha)
            - 0.30 * abs(turn)
            - 0.40 * length
            + bonus
        )
        score += 1.15 * (d @ offset) - 1.3 * abs(d @ offset)
        out.append(
            (
                score,
                alpha,
                turn,
                lead,
                Drop(at, yaw, bottom, radial=alpha, base=-1 if base is None else base.uid),
            )
        )
    return sorted(out, key=lambda t: -t[0])


def round_floor(obj, grasps, goal, others, world):
    """Resolve narrow spaces by separating the bearing from the source yaw.

    A circle has the same target footprint for every approach. Find free
    bearings once. Shift both pads together by less than their half length,
    leaving diametrically opposed contacts inside the pads. All candidates
    must still pass the normal swept hand and loaded-arm checks.
    """
    if obj.kind != "round" or not grasps:
        return []
    values = []
    offset = min(0.008, 0.087 * obj.size[0])
    for extra in (0.016, 0.009):
        gauge = Grip(np.pi / 2, obj.size[0], np.array([offset, 0.0]), 0.0, extra)
        options = sites(obj, gauge, goal, others, 1, 0.575, flex=True, dense=True)
        if not options:
            continue
        for source in grasps[:8]:
            for sign in (1, -1):
                side = source.yaw - sign * np.pi / 2
                g = replace(source, offset=direction(side) * offset, extra=extra)
                if not hand_space(obj.xy + g.offset, g.yaw, g.width, extra, others):
                    continue
                for score, alpha, initial, lead, site in options:
                    turn = wrap(alpha - side, 2 * np.pi)
                    d = replace(site, yaw=obj.yaw + turn)
                    if world.tried(obj, g, d):
                        continue
                    credit = score + 0.30 * (abs(initial) - abs(turn)) + g.quality * 6
                    values.append((credit, g, sign, alpha, turn, lead, d))
        if values:
            break
    return values


def carry(
    e,
    obj,
    dest,
    turn,
    lead,
    goal,
    others,
    detour=False,
    high=0.274,
    release_pitch=None,
    *,
    level=False,
    route=0,
):
    g = e.g
    alpha = dest.radial
    d = direction(alpha)
    a = e.yaw
    b = a + turn
    W = g.width
    dst = dest.xy + rot(turn) @ (e.src - obj.xy)
    entry = dst + lead * d
    m = clone(e.motion)
    old = len(m.seq)
    room = goal.clearance - obj.height - dest.bottom
    low_tilt = min(e.tilt, 0.265) if not level and abs(d[1]) > 0.49 and room > 0.047 else e.tilt
    if release_pitch is not None and release_pitch < e.tilt:
        low_tilt = release_pitch
    via = tree_route(e.lifted, entry, goal, goal.canopy + 0.083, detour)
    if route:
        from corridors import via_points

        via = via_points(e.lifted, entry, goal, route)
    pts = [e.lifted, *via, entry]
    length = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    path = length.sum()
    offset = 0.0
    for j, L in enumerate(length):
        n = max(1, int(np.ceil(L / 0.155)), int(np.ceil(abs(turn) * L / max(0.001, path) / 0.62)))
        for t in np.arange(1, n + 1) / n:
            spin = turn * (offset + t * L) / max(0.00001, path)
            if j == len(length) - 1 and t == 1:
                spin = turn
            xy = pts[j] * (1 - t) + pts[j + 1] * t
            pitch = e.tilt + (low_tilt - e.tilt) * ((offset + t * L) / max(0.00001, path))
            m.cart("carry", xy, high, a + spin, W, 0.0, tilt=-pitch, side=e.side + spin)
            if m.reason:
                return None, m.reason
        offset += L
    finish = e.tilt if release_pitch is None else release_pitch
    kw = dict(tilt=-finish, side=alpha)
    upper = dict(tilt=-low_tilt, side=alpha)
    mid_angle = 0.65 * finish + 0.35 * low_tilt
    middle = dict(tilt=-mid_angle, side=alpha)
    gap = np.clip(room - 0.018, 0.0035, 0.006)
    z = g.height + gap + dest.bottom
    approach = z + min(0.041, max(0.001, room - 0.024))
    mid = dst + 0.51 * lead * d
    mz = z + min(0.012, max(0.0005, (room - 0.021) * 0.42))
    if abs(finish - e.tilt) > 1.0e-6:
        # Keep the outer bottom edge almost on the support before opening.
        # Turn around that edge so the gift settles onto its whole footprint.
        edges = (obj.at(dest.xy, dest.yaw) - dst) @ d
        outer = np.max(edges) if finish > e.tilt else np.min(edges)

        def rotate_edge(t):
            return (outer * (1.0 - np.cos(t)) + g.height * np.sin(t)) * d, outer * np.sin(
                t
            ) + g.height * (np.cos(t) - 1)

        h, v = rotate_edge(finish - e.tilt)
        dst = dst + h
        z += v - 0.002
        h, v = rotate_edge(mid_angle - e.tilt)
        mid += h
        mz += v - 0.003
    if (room < 0.045 or d[1] > 0.55) and high > 0.148:
        m.cart("lower", entry, max(approach + 0.035, 0.148), b, W, 0.0, **upper)
    m.cart("lower", entry, approach, b, W, 0.0, **upper)
    m.cart("insert", mid, mz, b, W, 0.0, **middle)
    m.cart("place", dst, z, b, W, 0.0, hold=0.05, **kw)
    m.joint("release", m.q, g.open, g.open, 0.09)
    m.cart("back", mid, mz, b, W, g.open, nominal=g.open, **middle)
    m.cart("back", entry, approach, b, W, g.open, nominal=g.open, **upper)
    if e.tilt >= np.deg2rad(77) and obj.support > 0.01:
        # Fold the empty wrist up while withdrawing to the outside. Lifting
        # vertically from the short insertion lead would clip a low branch.
        m.cart(
            "back",
            entry + 0.043 * d,
            max(0.083, approach),
            b,
            W,
            g.open,
            nominal=g.open,
            tilt=-0.87,
            side=alpha,
        )
        m.cart(
            "back",
            entry + 0.106 * d,
            max(0.097, approach),
            b,
            W,
            g.open,
            nominal=g.open,
            tilt=-0.56,
            side=alpha,
        )
        m.cart(
            "withdraw",
            entry + 0.106 * d,
            0.23,
            b,
            W,
            g.open,
            nominal=g.open,
            tilt=-0.30,
            side=alpha,
        )
    else:
        if room < 0.045 or d[1] > 0.55:
            m.cart(
                "withdraw",
                entry,
                max(approach + 0.035, 0.148),
                b,
                W,
                g.open,
                nominal=g.open,
                **upper,
            )
        m.cart(
            "withdraw",
            entry,
            max(0.20, high) if route else high,
            b,
            W,
            g.open,
            nominal=g.open,
            **upper,
        )
    if m.reason:
        return None, m.reason
    collision = payload_reason(obj, m.seq, goal, others)
    if collision:
        return None, collision
    taken = swept_tree(e.motion.q, e.motion.w, m.seq[old:], goal)
    if taken:
        return None, "canopy:" + taken
    for outside in [False, True]:
        exit_m = clone(m)
        if outside:
            for xy, height in reversed(side_path(goal, entry)):
                exit_m.cart("leave-side", xy, height, b, m.w)
        exit_m.joint("observe", HOME, 0.026, hold=0.11)
        if exit_m.reason:
            why = exit_m.reason
            continue
        touched = swept_tree(m.q, m.w, exit_m.seq[len(m.seq) :], goal)
        if not touched:
            obstacle = neighbours(e.motion.q, e.motion.w, exit_m.seq[old:], others)
            if obstacle:
                return None, obstacle
            return Plan(obj, g, dest, exit_m.seq, dest.xy), ""
        why = "canopy:" + touched
    return None, why


def tight_approaches(pool):
    """Diversify the narrow passage when all free seats are on the second tier.

    Nearby bearings on one lid tend to fail at the same knuckle. Try each
    distinct pair of contacts on a low support before varying its bearing.
    A small outward offset buys clearance without touching a different face.
    """
    groups = {}
    for option in pool:
        score, g, sign, _, _, _, site = option
        outward = g.offset @ direction(g.yaw - sign * np.pi / 2)
        # Contact stability takes precedence over a shorter wrist rotation
        # when the grip is offset. Within one grip, use the lowest support.
        rank = (0.005 < outward < 0.016, g.quality, score - 3.0 * site.bottom)
        groups.setdefault((id(g), sign), []).append((rank, option))
    for values in groups.values():
        values.sort(key=lambda t: (t[1][-1].bottom, -t[1][0]))
    first = [values[0] for values in groups.values()]
    rest = [pair for values in groups.values() for pair in values[1:]]
    return [item for _, item in sorted(first, key=lambda x: x[0], reverse=True)] + [
        item for _, item in sorted(rest, key=lambda x: -x[1][0])
    ]


def choose(planner, world, q, w, budget, focus=None, oblique=False, diversify=False, *, edge=None):
    deadline = time.monotonic() + budget
    goal = world.goal
    active = world.targets if focus is None else [focus]
    order = sorted(active, key=lambda o: world.penalty(o) - rank_object(o, goal, active))
    # When there is no room for a second tier, an easy low placement
    # can take the only station that a tall package can reach. Try more
    # approaches for the tallest such item while the floor is still free.
    if focus is None and not oblique and len(order) > 1:
        tall = [
            o
            for o in order
            if o.height > max(0.062, goal.clearance - 0.055)
            and not world.failures[o.uid]
            and o.uid not in world.hidden
        ]
        if tall:
            candidate = max(tall, key=lambda o: o.height)
            first = choose(planner, world, q, w, min(2.35, budget * 0.48), focus=candidate)
            if first:
                return first
    for extra in (True,) if oblique else (False, True):
        for obj in order:
            others = [o for o in world.objects if o is not obj]
            # A recess with both sides supported can keep the load closer
            # to the centre than two distant tips on one side of the lid.
            high_box = obj.kind == "box" and obj.height > 0.075 and obj.size[0] > 0.073
            gs = list(
                source_grips(obj, others, extra or high_box or goal.canopy > 0.213, recess=True)
            )
            bases = world.bases if edge is None else []
            if time.monotonic() > deadline:
                return
            if not gs:
                planner.reasons["no-clear-fingers"] += 1
                continue
            pool = []
            for contact in gs[: (10 if high_box else 9 if extra else 5)]:
                g = tilted_grip(obj, contact, 0.21)
                if not g:
                    continue
                if not hand_space(obj.xy + g.offset, g.yaw, g.width, g.extra, others):
                    continue
                for sign in (1, -1):
                    ss = sites(
                        obj, g, goal, others, sign, 0.575, extra, bases, oblique, edge_radius=edge
                    )
                    for sc, alpha, turn, lead, d in ss:
                        if edge is not None:
                            from slide import track

                            tmp = replace(obj, xy=d.xy, yaw=d.yaw, poly=obj.at(d.xy, d.yaw))
                            if (
                                np.linalg.norm(obj.xy - d.xy) < 0.065
                                or track(tmp, goal, others, alpha, 0.167) is None
                            ):
                                continue
                        if g.recess and d.bottom:
                            continue
                        if not world.tried(obj, g, d):
                            credit = sc + g.quality * 6
                            if goal.canopy > 0.213:
                                # Prefer the near side and avoid carrying across the crown.
                                credit += 0.38 * ((obj.xy - goal.xy) @ direction(alpha)) / 0.45
                                credit += 0.46 * np.sin(alpha)
                                credit += 5.0 * min(
                                    0.014, g.offset @ direction(g.yaw - sign * np.pi / 2)
                                )
                            if high_box:
                                outward = g.offset @ direction(g.yaw - sign * np.pi / 2)
                                # Take the load towards the outside to make room
                                # for the palm. Retain the whole contact strip on
                                # the side, even when the package is very narrow.
                                half = 0.5 * np.ptp(obj.poly @ direction(g.yaw - np.pi / 2))
                                offset = min(0.017, max(0.0, half - 0.024), obj.height - 0.075)
                                credit += 10.0 * (offset - abs(outward - offset))
                            pool.append((credit, g, sign, alpha, turn, lead, d))
            if extra and not oblique and len(bases) >= 4 and all(s[-1].bottom for s in pool):
                pool.extend(round_floor(obj, gs, goal, others, world))
            if not pool:
                planner.reasons["no-slot"] += 1
                continue
            starts = {}
            count = 0
            # Use offset diversification on a retry. On the initial search
            # preserve the ordinary broad centred contact whenever it works.
            tight = diversify and extra and not oblique and all(opt[-1].bottom for opt in pool)
            queue = tight_approaches(pool) if tight else sorted(pool, key=lambda t: -t[0])
            for score, g, sign, alpha, turn, lead, d in queue:
                if time.monotonic() > deadline:
                    return
                # A lower angle near the front gives the wrist room at the rail.
                room = goal.clearance - obj.height - d.bottom
                pitches = (0.21, 0.45) if obj.kind == "contour" and room > 0.039 else (0.49, 0.21)
                # A narrow indentation gives three contacts near vertical.
                # Delay pitching the wrist until the final approach.
                if g.recess and room > 0.039:
                    pitches = (0.08, 0.21, 0.45)
                if obj.kind == "round" and not d.bottom and np.linalg.norm(g.offset) > 0.006:
                    pitches = (0.21, 0.315, 0.49)
                if d.bottom:
                    pitches = (0.37, 0.49, 0.56) if room > 0.036 else (0.49, 0.56, 0.4)
                if oblique:
                    pitches = (
                        (0.56, 0.49, 0.595)
                        if d.bottom
                        else ((0.315, 0.49, 0.21) if room < 0.05 else (0.21, 0.315, 0.49))
                    )
                if not extra:
                    pitches = pitches[:1]
                elif np.linalg.norm(obj.xy - goal.xy) < goal.canopy + obj.size[0] * 0.6 + 0.055:
                    # A wall can block the tilted wrist even though a nearly
                    # vertical grip fits in the gap beside the branches.
                    pitches = tuple(dict.fromkeys((*pitches, 0.08, 0.0)))
                if obj.kind == "box" and goal.canopy > 0.213:
                    pitches = (0.665, 0.52) if not extra else (0.58, 0.71, 0.35)
                for pitch in pitches:
                    flips = (0,) if not extra else (0, -1 if g.yaw > 0.0 else 1)
                    for flip in flips:
                        key = (id(g), sign, pitch, flip)
                        if key not in starts:
                            for detour in (False, True):
                                e, why = approach(
                                    planner.arm,
                                    q,
                                    w,
                                    obj,
                                    g,
                                    goal,
                                    others,
                                    pitch,
                                    sign,
                                    flip,
                                    detour,
                                )
                                if e:
                                    break
                                planner.reasons[why] += 1
                                if ":above:" not in why and not why.startswith("above:"):
                                    break
                            starts[key] = e
                        e = starts[key]
                        if e is None:
                            continue
                        finishes = (0.42, 0.49, 0.55) if pitch <= 0.21 else (max(0.48, pitch), 0.57)
                        if oblique:
                            if pitch == 0.315:
                                finishes = (0.425, 0.49, 0.53)
                            if pitch > 0.55:
                                finishes = (pitch, 0.625)
                        if obj.kind == "box" and goal.canopy > 0.213:
                            finishes = (pitch + 0.08, pitch + 0.17, pitch)
                        for finish in finishes:
                            plan, why = carry(
                                e, obj, d, turn, lead, goal, others, release_pitch=finish
                            )
                            if plan is not None:
                                plan.score = score
                                return plan
                            planner.reasons[why] += 1
                            if "carry:" in why or "lower:" in why:
                                break
                        count += 1
                        if time.monotonic() > deadline:
                            return
                if count >= ((68 if extra else 18) if high_box else (32 if extra else 9)):
                    break
