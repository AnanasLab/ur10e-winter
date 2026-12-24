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
