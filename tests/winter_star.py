"""Gravitational seating tests and a local unladen robot approach on the shared servo."""
from socket_servo import setup, replay, solve, target, Q0, TABLE
from sorbonne.winter import leader_root, STAR_CENTER
from sorbonne_control import Env
from sorbonne_control.tasks import make
import numpy as np
import sys


def approach():
    s, c, b = setup()
    start = np.linalg.solve(TABLE, np.array(make("ornaments", 3, count=10, extra=3).props()[-1]["pose"]))
    yaw = np.arctan2(start[1,0], start[0,0]) % np.pi
    try:
        for name, p in [("start", start[:3,3]),
                        ("leader", np.array([*np.linalg.solve(TABLE, np.array(s["pose"])[:,3])[:2], leader_root(s)]))]:
            q = Q0
            path = []
            for dz, width in [(.061, .03), (0, .03), (0, .06), (.061, .06)]:
                center = (TABLE @ [p[0], p[1], p[2] + STAR_CENTER + dz, 1])[:3]
                q = solve(center, yaw, np.deg2rad(45), width, q, 1)
                assert q is not None
                path.append(target(q, width))
            result = replay(c, b, path)
            print(name, "approach", result, flush=True)
            assert isinstance(result, int), result
    finally:
        c.close()


def drop(engine):
    with Env(engine=engine, quality="off") as env:
        # Raise only the upper branch model in the last case. The judge
        # must yield the same result at different insertion heights.
        for x, raise_by, expected in ((0, 0, 3), (.002, 0, 3), (.065, 0, 0), (0, .010, 3)):
            w = make("ornaments", 0, count=3)
            s = w.props()
            for item in s[:2]:
                item["size"][2] += raise_by
            t = np.array(s[0]["pose"])
            t[:3, 3] += t[:3, :3] @ [x, 0, s[1]["size"][2] + .005]
            s[-1]["pose"] = t.tolist()
            env.reset(s)
            w.attach(env)
            env.advance(100)
            r = w.finish(env, "timeout")
            print(engine, "offset", x, "tip", s[1]["size"][2],
                  r["counted"], r["score"], r["completed_s"], flush=True)
            assert r["score"] == expected, r


if __name__ == "__main__":
    drop(sys.argv[1])
    if sys.argv[1] == "mujoco":
        approach()
