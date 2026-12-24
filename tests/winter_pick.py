"""Known-coordinate diagnostic on the simulated robot only, no perception."""

from examples.motion import solve
from sorbonne_control import Env
from sorbonne_control.tasks import make
from sorbonne_control.layout import INV
import sys, numpy as np


def check(e, task, k, width, opening, zoff, yaw):
    w = make(task, 0, count=3, diameter=65) if task == "ornaments" else make(task, 5, count=1)
    e.reset(w.props())
    w.attach(e)

    def current():
        return (INV @ e.scene.truth["objects"][k]["pose"])[:3, 3]

    x, y, z = current()
    z += zoff
    top = 0.14
    q = e.observe()["q"]
    for h, cmd, actual in [
        (top, opening, opening),
        (z, opening, opening),
        (z, 0.0, opening),
        (top, 0.0, width),
        (top, opening, opening),
    ]:
        # These are diagnostic ground-truth poses. The cup rolls downhill
        # between approach and closure on the calibrated, tilted surface.
        if task == "ornaments" and h == z and cmd:
            x, y = current()[:2]
        q = solve(x, y, h, yaw, actual, q)
        if h == z and cmd:
            # Approach at a speed that leaves room to brake above the table.
            e.follow_trajectory([(1., q, cmd)])
        else:
            e.set_target(q, cmd)
        for t in range(450):
            e.advance()
            obs = e.observe()
            if (
                t > 10 and not e.path
                and np.max(abs(obs["q"] - q)) < 0.0004
                and np.max(abs(obs["dq"])) < 0.005
                and (
                    abs(obs["gripper_width"] - cmd) < 0.0004
                    or (cmd == 0 and e.scene.pinched)
                )
            ):
                break
            if e.blocked:
                raise RuntimeError(f"{k} at tick {e.tick}: {e.controller.why}")
        else:
            raise TimeoutError(f"{k} at height {h}, command {cmd}")
        e.advance(18)
        if cmd == 0:
            print("pad N", k, tuple(round(x, 3) for x in e.scene.pad_loads.values()), flush=True)
        print(
            k,
            h,
            cmd,
            t,
            np.round(current(), 4),
            round(e.observe()["gripper_width"], 4),
            e.controller.why,
            e.scene.contacts,
            flush=True,
        )
        if h == top and cmd == 0:
            lift = current()[2] - z + zoff
    print("lift", k, lift, flush=True)
    e.scene.monitor = None
    return lift


if __name__ == "__main__":
    with Env(engine=sys.argv[1] if len(sys.argv) > 1 else "isaac", quality="off") as e:
        if len(sys.argv) <= 2:
            check(e, "ornaments", "ball1", 0.065, 0.094, 0.018, 0.0)
        check(e, "snowmen", "base0", 0.076, 0.096, 0.036, 0.0)
