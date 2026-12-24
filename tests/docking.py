"""Release tests from initial clearance/offset, no joint or attachment constraints."""

from probe import assembled
from sorbonne_control import Env
from sorbonne_control.tasks import make
from sorbonne_control.layout import INV
import numpy as np, sys, json


def run(engine):
    with Env(engine=engine, quality="off") as env:
        for mode in ["ornaments", "snowmen"]:
            for off in [0, 2, 3, 6]:
                t = make(mode, 0, count=3, extra=0)
                ss = t.props()
                assembled(ss, offset=0.002 if mode == "ornaments" else 0.0)
                for i, s in enumerate(ss):
                    A = np.asarray(s["pose"])
                    if mode == "ornaments":
                        if s["form"] != "ornament":
                            continue
                        A[:3, 3] += A[:3, 0] * off * 0.001
                    else:
                        if i % 3 == 0:
                            continue
                        # One open joint at a time on alternate bases.
                        if i // 3 == 1 and i % 3 == 1:
                            continue
                        A[:3, 3] += A[:3, 0] * off * 0.001 + A[:3, 2] * 0.009
                    s["pose"] = A.tolist()
                env.reset(ss)
                t.attach(env)
                before = list(t.active)
                env.advance(30)
                print(
                    json.dumps(
                        dict(
                            mode=mode,
                            offset_mm=off,
                            initial=before,
                            kept=list(t.active),
                            events=len(t.events),
                        )
                    ),
                    flush=True,
                )
                env.scene.monitor = None


if __name__ == "__main__":
    run(sys.argv[1])
