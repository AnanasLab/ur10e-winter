"""Issue an inadmissible goal through the public SDK and recover in the same episode."""

from examples.transfer import ik
from sorbonne import Q0
from sorbonne_control import Env
import sys
import numpy as np


def verify(env):
    observations = []
    obs = env.reset()
    below = ik(0.0, 0.0, -0.045, Q0)
    overshoots = []

    def audit(e):
        c = e.controller
        d, s = c.guard.inspect(c.x, 0.02)
        assert s >= 0.005 - 1e-8 and d >= -1e-9, (d, s)
        overshoots.append(d)

    env.on_tick = audit
    for _ in range(55):
        obs = env.step(below, 0.09)
        observations.append(obs["motion_blocked"])
    assert any(observations)
    assert np.max(abs(obs["dq"])) < 1e-7
    assert min(overshoots) < 0.001
    for _ in range(50):
        obs = env.step(Q0, 0.09)
    assert np.max(abs(obs["q"] - Q0)) < 1e-5 and not obs["motion_blocked"]
    print(
        "floor and withdrawal passed, blocked decisions",
        sum(observations),
        "minimum sampled clearance mm",
        min(overshoots) * 1000,
    )


if __name__ == "__main__":
    with Env(
        engine=sys.argv[1] if len(sys.argv) > 1 else "mujoco", quality="off"
    ) as env:
        verify(env)
