"""Replay identical joint targets before task contact in all modes. No policy wall jitter."""

import hashlib, sys, json, numpy as np
from sorbonne import Q0
from sorbonne_control import Env
from sorbonne_control.tasks import make
from sorbonne_control.control import DT

with Env(engine=sys.argv[1], quality="off") as e:
    assert DT == 0.008 and e.scene.cfg.physics_hz == 500
    traces = []
    for mode in ("ring", "tree", "ornaments", "snowmen"):
        t = make(
            mode, 3, count=1 if mode == "snowmen" else 3 if mode == "ornaments" else 5
        )
        obs = e.reset(t.props())
        t.attach(e)
        keys = sorted(obs)
        trace = []
        for delta, width in [(0.08, 0.065), (-0.04, 0.093), (0.0, 0.015)]:
            e.set_target(Q0 + [delta, 0, 0, 0, 0, 0], width)
            for _ in range(80):
                e.advance()
                o = e.observe()
                assert sorted(o) == keys and not e.scene.pinched
                trace.append(
                    np.r_[
                        o["q"],
                        o["dq"],
                        o["gripper_width"],
                        o["motion_blocked"],
                        o["time"],
                        e.controller.frames["tcp"].ravel(),
                    ]
                )
        e.scene.monitor = None
        a = np.stack(trace)
        traces.append(a)
        assert np.array_equal(traces[0], a), np.max(abs(traces[0] - a))
        print(
            mode, len(trace), keys, hashlib.sha256(a.tobytes()).hexdigest(), flush=True
        )
