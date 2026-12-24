"""Short table slides under the crown, with the gap fixed throughout."""

import numpy as np
import time

from geometry import hull, bounds, wrap, rot
from arm import HOME, axis_angle
from plan import Motion, Plan
from packing import overlap, Grip, Drop
from insert import direction, side_path
from sidegrip import envelope
from collision import swept_tree, neighbours, hit_tree


def track(obj, goal, others, angle, r, *, min_travel=0.014):
    d = direction(angle)
    offset = obj.xy - goal.xy
    axial = d @ offset
    cross = offset - axial * d
    h = r * r - cross @ cross
    if h <= 0 or axial <= 0:
        return
    travel = axial - np.sqrt(h)
    if travel < min_travel or travel > 0.33:
        return
    at = obj.xy - travel * d
    cloud = hull(np.vstack((obj.poly, obj.poly - travel * d)))
    # Leave room for translation errors and a few degrees of yaw.

    guard = hull(
        np.vstack([cloud + u for u in (np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * 0.011)])
    )
    if np.any(cloud < bounds[:2]) or np.any(cloud > bounds[2:]):
        return
    if any(overlap(guard, o.poly) > 1e-7 for o in others):
        return
    import cv2

    if cv2.pointPolygonTest(guard.astype("f"), tuple(goal.xy), True) > -0.079:
        return
    if hit_tree(np.c_[guard, np.full(len(guard), obj.height + 0.006)], goal, 0.012):
        return
    return at, d, travel


def choices(obj, goal, others):
    delta = obj.xy - goal.xy
    alpha = np.arctan2(delta[1], delta[0])
    angles = [alpha]
    if obj.kind == "box":
        face = alpha + wrap(obj.yaw - alpha, np.pi / 2)
        angles = [face, alpha] if abs(face - alpha) < 0.20 else [face]
    for a in angles:
        for radius in (0.167, 0.170, 0.181, 0.151, 0.190):
            line = track(obj, goal, others, a, radius)
            if line is not None:
                yield a, line


def run(planner, q, w, obj, goal, others, a, line, deadline, *,
        swivel=0, pitches=(46, 57, 34, 67, 22), gap=0.023):
    at, d, travel = line
    width = 0.018
    end = Drop(at, obj.yaw)
    half = np.max((obj.poly - obj.xy) @ d)
    side = a + np.deg2rad(swivel)
    yaw = axis_angle(q) + wrap(side + np.pi / 2 - axis_angle(q))
    for degrees in pitches:
        pitch = np.deg2rad(degrees)
        kw = dict(tilt=-pitch, side=side)
        for ang in (yaw, yaw + (-np.pi if yaw > axis_angle(q) else np.pi)):
            if time.monotonic() > deadline:
                return
            roll = 1 if np.sin(ang - side) > 0 else -1
            pts, _ = envelope(18, 18, roll, degrees)
            z = 0.0055 - pts[:, 2].min()
            low = pts[pts[:, 2] + z < obj.height - 0.002]
            if not len(low):
                continue
            # Rotate the wrist about the contact, keeping travel normal to
            # the box face. Centre the leading fingertip on that face.
            uv = low[:, :2] @ rot(side - a).T
            x = uv[:, 0].min()
            y = uv[uv[:, 0] < x + 0.0005, 1]
            lateral = (y.min() + y.max()) * 0.5 if swivel else 0.0
            shift = (half - x) * d - lateral * np.array([-d[1], d[0]])
            start = obj.xy + shift + gap * d
            dest = at + shift
            for detour in (False, True):
                m = Motion(planner.arm, q, width, goal)
                if detour:
                    for pt, h in side_path(goal, start):
                        m.cart("approach-side", pt, h, ang, width)
                m.cart("above", start, 0.214, ang, width, **kw)
                m.cart("approach", start, z + 0.057, ang, width, **kw)
                m.cart("lower", start, z, ang, width, **kw)
                if m.reason:
                    planner.reasons["slide:" + m.reason] += 1
                    continue
                fetch = len(m.seq)
                n = int(np.ceil((travel + gap) / 0.034))
                for pos in np.linspace(start, dest, n + 1)[1:]:
                    m.cart("slide", pos, z, ang, width, **kw)
                for pos in np.linspace(dest, start, n + 1)[1:]:
                    m.cart("back", pos, z, ang, width, **kw)
                m.cart("withdraw", start, 0.214, ang, width, **kw)
                if detour:
                    for pt, h in reversed(side_path(goal, start)):
                        m.cart("leave-side", pt, h, ang, width)
                m.joint("observe", HOME, width, hold=0.08)
                why = (
                    m.reason
                    or swept_tree(q, width, m.seq, goal)
                    or neighbours(q, width, m.seq, others)
                    or neighbours(q, width, m.seq[:fetch], [obj])
                )
                if why:
                    planner.reasons["slide:" + why] += 1
                    continue
                g = Grip(ang, width, np.zeros(2), 0.0, extra=0.0, height=z)
                plan = Plan(obj, g, end, m.seq, at, method="slide", side_pitch=degrees)
                plan.swivel = swivel
                return plan


def slide(planner, world, q, w, deadline, focus=None):
    goal = world.goal
    if not goal or goal.mode != "tree":
        return
    order = sorted(
        world.targets if focus is None else [focus],
        key=lambda o: np.linalg.norm(o.xy - goal.xy) + world.penalty(o),
    )
    for o in order:
        if time.monotonic() >= deadline:
            return
        if ((planner.slide_boxes_only and o.kind != "box")
                or o.uid in world.hidden or o.support > 0.005
                or world.slides[o.uid] >= 2 or o.views < 2):
            continue
        if o.height / 2 > 0.118:
            continue
        others = [b for b in world.objects if b.uid != o.uid]
        for angle, line in choices(o, goal, others):
            if world.tried(
                o, Grip(angle + np.pi / 2, 0.018, np.zeros(2), 0.0), Drop(line[0], o.yaw)
            ):
                continue
            result = run(planner, q, w, o, goal, others, angle, line, deadline)
            if result:
                result.slide_kind = "direct"
                return result


def prefer_slide(planner, world, q, w, carry, deadline):
    """Preserve normal carries. Try a face push for a marginal or failed grip."""
    if not planner.allow_slide or carry.follow or carry.drop.staging:
        return carry
    obj = carry.obj
    # Usable opening is 140 mm. A normal grip needs 16 mm of free
    # aperture plus a few mm of allowance for pose error.
    failed = (world.failures[obj.uid] or obj.uid in world.hidden
              or (obj.views == 2 and not obj.edge_views and obj.confidence < 0.38))
    if not failed and (obj.kind != "box" or min(obj.size) + 0.019 < 0.140):
        return carry
    until = min(deadline, time.monotonic() + 1.3)
    candidates = [obj] if not failed else sorted(
        (o for o in world.targets if o.kind == "box"
         and (min(o.size) + 0.019 >= 0.140 or world.failures[o.uid])),
        key=lambda o: -min(o.size),
    )
    for o in candidates:
        if time.monotonic() >= until:
            break
        plan = slide(planner, world, q, w, until, focus=o)
        if plan:
            return plan
    return carry


def bring_to_edge(planner, world, q, w, deadline):
    """Plan a short final slide from a free landing on the table."""
    from insert import choose
    from dataclasses import replace
    from copy import copy

    if not world.goal or world.goal.mode != "tree":
        return
    for o in world.targets:
        if (
            o.kind != "box"
            or o.uid in world.hidden
            or o.support > 0.005
            or world.regrips[o.uid]
            or world.slides[o.uid] >= 2
        ):
            continue
        for r in (0.232, 0.264):
            if time.monotonic() >= deadline:
                return
            future = copy(world)
            future.failed_grips = {}
            future.failed_routes = {}
            first = choose(
                planner, world, q, w, min(0.45, deadline - time.monotonic()), focus=o, edge=r
            )
            if not first:
                continue
            xy = first.expected
            yaw = first.drop.yaw
            staged = replace(o, xy=xy, yaw=yaw, poly=o.at(xy, yaw))
            future.objects = [staged if b.uid == o.uid else b for b in world.objects]
            follow = slide(planner, future, HOME, first.grip.open, deadline, focus=staged)
            if follow:
                first.method = "edge"
                first.drop.staging = True
                first.follow = follow
                return first
