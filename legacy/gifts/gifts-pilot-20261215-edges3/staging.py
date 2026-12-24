"""Look one pickup ahead before carrying a blocked gift to a free patch of table."""

from copy import copy
from dataclasses import replace
import time
import numpy as np
from geometry import wrap, bounds, rot
from packing import Drop, source_grips, overlap, hand_space
from plan import transfer, rank_object
from arm import HOME


def patches(obj, goal, others):
    side = np.sign(obj.xy[0] - goal.xy[0]) or 1.0
    for s in (side, -side):
        for x, y in ((0.412, 0.015), (0.47, -0.081), (0.482, 0.079), (0.368, -0.131), (0.53, -0.024)):
            p = np.array([s * x, y])
            if np.linalg.norm(p - obj.xy) < 0.1:
                continue
            if np.linalg.norm(p - goal.xy) < goal.canopy + 0.148:
                continue
            if any(np.linalg.norm(p - o.xy) < 0.16 for o in others):
                continue
            yield p


def previews(planner, obj, q, w, goal, others, world, deadline):
    grasps = list(source_grips(obj, others, False))
    if not grasps:
        grasps = list(source_grips(obj, others, True))
    if not grasps:
        return
    from inclined import angled

    # Prefer a straight pickup away from the wall. Rotation on the table turns
    # the desired opposing faces toward an available insertion route.
    tried = 0
    for p in patches(obj, goal, others):
        sign = np.sign(p[0] - goal.xy[0])
        for angle in [1.25 * sign, 0.16 * sign, -0.78 * sign]:
            for g in grasps[:3]:
                if time.monotonic() >= deadline:
                    return
                turn = wrap(angle - g.yaw)
                yaw = obj.yaw + turn
                drop = Drop(p, yaw, staging=True)
                if world.tried(obj, g, drop):
                    continue
                poly = obj.at(p, yaw)
                if np.any(poly < bounds[:2] + 0.025) or np.any(poly > bounds[2:] - 0.025):
                    continue
                if any(overlap(p + 1.25 * (poly - p), o.poly) > 0 for o in others):
                    continue
                if not hand_space(p + rot(turn) @ g.offset, g.yaw + turn, g.width, g.extra, others):
                    continue
                for detour in (False, True):
                    first, why = transfer(
                        planner.arm, q, w, obj, g, drop, goal, others, high=0.244, detour=detour
                    )
                    if first:
                        yield first, replace(obj, xy=p, yaw=yaw, poly=poly, support=0.0)
                        break
                    planner.reasons["regrasp:" + why] += 1
                    if not why.startswith(("above:", "carry:", "observe:", "canopy:")):
                        break
                if not first:
                    # A low branch can prevent a vertical pickup. Try an
                    # outward tilt, held constant during the first transfer.
                    first = angled(planner, q, w, obj, goal, others, [(g, drop)], deadline)
                    if first:
                        yield first, replace(obj, xy=p, yaw=yaw, poly=poly, support=0.0)
                tried += 1
                if tried >= 18:
                    return


def regrasp(planner, world, q, w, deadline):
    from insert import choose

    goal = world.goal
    order = sorted(
        (o for o in world.targets if o.uid not in world.hidden and not world.regrips[o.uid]),
        key=lambda o: np.linalg.norm(o.xy - goal.xy) - 0.27 * rank_object(o, goal, world.targets),
    )
    candidates = []
    for obj in order:
        others = [o for o in world.objects if o is not obj]
        candidates.append(previews(planner, obj, q, w, goal, others, world, deadline))
    # Round robin prevents one hard object from consuming the whole budget.
    while candidates and time.monotonic() < deadline:
        for stream in candidates[:]:
            option = next(stream, None)
            if option is None:
                candidates.remove(stream)
                continue
            first, after = option
            preview = copy(world)
            preview.objects = [after if o is first.obj else o for o in world.objects]
            preview.failed_grips = {}
            preview.failed_routes = {}
            budget = min(1.1, deadline - time.monotonic())
            if budget <= 0:
                return
            future = choose(planner, preview, HOME, 0.026, budget, focus=after)
            if future is not None:
                planner.reasons["regrasp-verified"] += 1
                first.score = future.score
                return first
            planner.reasons["regrasp-no-continuation"] += 1
