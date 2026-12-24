"""Known-layout control test, only for --demo --task ring. No oracle or contact overrides."""

import numpy as np
from sorbonne import Q0
from examples.motion import solve
from sorbonne_control.layout import target_center

center = target_center("ring", 0)
sx, sy = center + [0.30, 0.015]
dx, dy = center[0] + 0.07, center[1] - 0.02
steps = []
q = Q0
for x, y, z, w in [
    (sx, sy, 0.153, 0.091),
    (sx, sy, 0.047, 0.091),
    (sx, sy, 0.047, 0.0),
    (sx, sy, 0.153, 0.0),
    (dx, dy, 0.153, 0.0),
    (dx, dy, 0.053, 0.0),
    (dx, dy, 0.053, 0.091),
    (dx, dy, 0.153, 0.091),
]:
    q = solve(x, y, z, np.deg2rad(34), 0.091, q)
    steps.append((q, w))
i = 0
at = None


def policy(obs):
    global i, at
    if i == len(steps):
        return {"finish": True}
    q, w = steps[i]
    if (
        np.max(np.abs(obs["q"] - q)) < 0.0004
        and np.max(abs(obs["dq"])) < 0.006
        and (
            obs["gripper_width"] <= 0.0604 if w == 0 else obs["gripper_width"] > 0.0906
        )
    ):
        if at is None:
            at = obs["time"]
        if obs["time"] - at >= 0.15:
            i += 1
            at = None
            if i == len(steps):
                return {"finish": True}
    return steps[i]
