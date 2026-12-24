"""One reproducible physical pick-and-place task. Positions are in table coordinates."""

import numpy as np
from sorbonne import block, table_pose

START = (-0.06, 0.015)
GOAL = (0.06, 0.015)
SIDE = 0.05


def props():
    return [
        block(
            "cube",
            pose=table_pose(*START, SIDE / 2 + 0.0002),
            size=[SIDE] * 3,
            mass=0.04,
        )
    ]


def position(truth):
    return (np.linalg.inv(table_pose()) @ truth["objects"]["cube"]["pose"])[:3, 3]


from sorbonne.model import RUBBER_PADS


class Transfer:
    """Example rules only. A push or a cube still touching a pad cannot pass."""

    allowed = {tuple(sorted(("cube", x))) for x in (*RUBBER_PADS, "working_surface")}

    def __init__(self):
        self.stable = 0
        self.lift = 0.0
        self.success_at = None
        self.error = None

    def props(self):
        return props()

    def update(self, env):
        state = env.scene.truth
        p = position(state)
        self.error = float(np.linalg.norm(p - [*GOAL, SIDE / 2]))
        pads = all(tuple(sorted(("cube", n))) in env.active for n in RUBBER_PADS)
        if pads:
            self.lift = max(self.lift, float(p[2] - SIDE / 2))
        released = not any(
            "cube" in pair and RUBBER_PADS.intersection(pair) for pair in env.active
        )
        stable = (
            self.lift >= 0.050
            and released
            and self.error <= 0.005
            and ("cube", "working_surface") in env.active
            and np.linalg.norm(state["objects"]["cube"]["velocity"][:3]) < 0.01
        )
        self.stable = self.stable + 1 if stable else 0
        if self.stable >= 25 and self.success_at is None:
            self.success_at = env.tick
