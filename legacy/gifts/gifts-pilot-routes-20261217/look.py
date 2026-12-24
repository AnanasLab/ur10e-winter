"""Choose a second high viewpoint when RGB observations are incomplete."""

import numpy as np
from arm import HOME, Way, fast, ik, INV
from geometry import T
from collision import swept_tree, neighbours


def viewpoint(planner, world, q, w, index=0, home=False):
    # Move at the observation height only. The same stand, tree and object
    # clearance tests are used for looking, transporting and returning.
    g = world.goal
    if g is None:
        return
    width = min(0.14, max(0.0, w))

    def reachable(target):
        if target is None or np.max(np.abs(target - q)) < 0.004:
            return
        if not planner.arm.clear(q, width, target, width):
            return
        steps = [Way("look", target, width, width, 0.10)]
        if swept_tree(q, width, steps, g) or neighbours(q, width, steps, world.objects):
            return
        return steps[0]

    if home:
        return reachable(HOME)
    points = getattr(g, "conflicts", [])
    if points:
        from geometry import rig

        # Select a disputed patch and favour a new line of sight onto it.
        pts = np.asarray(points)
        keys, counts = np.unique(np.rint(pts / 0.055).astype(int), axis=0, return_counts=True)
        target = 0.055 * keys[np.argsort(-counts)[(index // 2) % min(4, len(keys))]]
        eyes = [c.eye for _, c, _ in getattr(g, "wrists", [])]
        options = []
        for dx, dy in (
            (0.19, 0.085),
            (-0.19, 0.085),
            (0.25, 0.0),
            (-0.25, 0.0),
            (0.0, 0.155),
            (0.135, -0.055),
            (-0.135, -0.055),
            (0.085, 0.10),
            (-0.085, 0.10),
        ):
            m = INV @ fast(HOME)[0]
            m[:2, 3] += [dx, dy]
            candidate = ik(T @ m, HOME)
            if candidate is None:
                continue
            cam = rig(candidate)["wrist"]
            uv = cam.pixels(target[None])[0] / cam.wh
            if np.any(abs(uv - 0.5) > 0.43) or (target - cam.eye) @ cam.C[:3, 2] < 0.10:
                continue
            baseline = min((np.linalg.norm(cam.eye - eye) for eye in eyes), default=0.2)
            merit = (
                min(0.23, baseline)
                - 0.17 * np.linalg.norm(uv - 0.5)
                - 0.024 * np.linalg.norm(candidate - q)
            )
            options.append((merit, candidate))
        for _, candidate in sorted(options, key=lambda t: -t[0]):
            step = reachable(candidate)
            if step is not None:
                g.look_at = target
                return step
    uncertain = [o for o in world.active if o.uid in world.hidden]
    candidates = uncertain or world.active
    if candidates:
        o = min(candidates, key=lambda a: a.confidence + 0.09 * a.views)
        sign = np.sign(o.xy[0] - g.xy[0]) or 1.0
    else:
        sign = 1.0
    if index % 2:
        sign = -sign
    for x, y in ((0.143 * sign, 0.014), (0.102 * sign, 0.063), (-0.13 * sign, 0.015)):
        m = INV @ fast(HOME)[0]
        m[:2, 3] += [x, y]
        target = ik(T @ m, HOME)
        step = reachable(target)
        if step is not None:
            return step
