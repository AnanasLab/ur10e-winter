"""Scripted transfer of the oval tin in seed 0. Calibration fixture only."""

import numpy as np
from sorbonne import Q0
from examples.motion import solve

sx, sy = 0.1490, 0.0084
dx, dy = -0.211325, 0.044973
width = 0.098
yaw = 0.0
steps = []
q = Q0
for x, y, z, w in [
    (sx, sy, 0.15, width),
    (sx, sy, 0.047, width),
    (sx, sy, 0.047, 0.0),
    (sx, sy, 0.15, 0.0),
    (dx, dy, 0.15, 0.0),
    (dx, dy, 0.053, 0.0),
    (dx, dy, 0.053, width),
    (dx, dy, 0.15, width),
]:
    q = solve(x, y, z, yaw, width, q)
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
        and np.max(np.abs(obs["dq"])) < 0.006
        and (
            obs["gripper_width"] <= 0.0782
            if not w
            else obs["gripper_width"] >= width - 0.0004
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
