"""Check both spawn and witness arrangements in the requested backend."""

import sys, json, math
import numpy as np
from sorbonne_control import Env
from sorbonne_control.gifts import Gifts
from fixture import fixture
from sorbonne.festive import volume
from sorbonne_control.runner import encode


def run(env, task, ss, fn=None):
    env.reset(ss)
    task.attach(env)
    if fn:
        fn(env)
    return task.finish(env)


def check(engine, n):
    good = True
    with Env(engine=engine, quality="off") as env:
        for i in range(n):
            for mode in ["ring", "tree"]:
                t = Gifts(mode, i, demo=i == 0)
                for s in t.specs[:-1]:
                    assert (
                        abs(s["mass"] / s["density"] - volume(s["form"], s["size"]))
                        < 1e-9
                    )
                for packed in [False, True] if i == 0 else [False]:
                    ss = (
                        t.props()
                        if not packed
                        else [
                            dict(s, pose=tr)
                            for s, tr in zip(t.specs, fixture(mode, t.specs))
                        ]
                        + [t.specs[-1]]
                    )
                    res = run(env, t, ss)
                    drift = max(
                        np.linalg.norm(
                            env.scene.truth["objects"][s["name"]]["pose"][:3, 3]
                            - s["pose"][:3, 3]
                        )
                        for s in ss
                    )
                    ok = (
                        res["score"] == len(t.names) * int(packed)
                        and not t.terminal
                        and drift < 0.003
                    )
                    print(
                        encode(
                            dict(
                                ok=ok,
                                packed=packed,
                                drift_mm=round(1000 * drift, 4),
                                **res,
                            )
                        ),
                        flush=True,
                    )
                    good = good and ok
    if not good:
        raise RuntimeError("See failed cases")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]))
