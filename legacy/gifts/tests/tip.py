"""A deliberate collision in the known demo layout, testing terminal failure."""

import numpy as np
from sorbonne import Q0
from examples.motion import solve
from sorbonne_control.layout import target_center

center = target_center("tree", 0)
steps = []
q = Q0
for x, z in [(0.086, 0.335), (0.355, 0.335), (0.086, 0.335)]:
    q = solve(x - 0.31 + center[0], center[1], z, np.pi / 2, 0.015, q)
    steps.append((q, 0.015))
i = 0


def policy(obs):
    global i
    if i == len(steps):
        return {"finish": True}
    q, w = steps[i]
    if np.max(abs(obs["q"] - q)) < 0.0004 and np.max(abs(obs["dq"])) < 0.005:
        i += 1
        if i == len(steps):
            return {"finish": True}
    return steps[i]
