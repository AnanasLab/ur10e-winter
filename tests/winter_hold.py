"""Release from 0.35 mm and require continuous support under gravity."""
from probe import assembled
from sorbonne_control import Env
from sorbonne_control.tasks import make
import sys

with Env(engine=sys.argv[1], quality="off") as env:
    failures = 0
    for i, d in enumerate((80, 80, 80, 80, 50, 70, 55, 60, 65, 75, 50, 80)):
        seed = [37, 0, 16, 22, 37, 3, 37, 2, 49, 84, 23, 1][i]
        w = make("ornaments", seed, count=10, extra=3, diameter=d)
        env.reset(assembled(w.specs))
        w.attach(env)
        env.advance(10)
        row = w.finish(env)
        print("hold", seed, d, row["score"], row["reasons"], flush=True)
        if row["reasons"]:
            states = env.scene.truth["objects"]
            for key in row["reasons"]:
                if key == "star":
                    print("star", [x for x in row["events_500hz"] if x[2] == key][:6],
                          "pose", states[key]["pose"].round(5), flush=True)
                    continue
                ball = states[key]["pose"]
                cup = states["noel"+key[4:]]["pose"]
                print("lost", key, "events", [x for x in row["events_500hz"] if x[2] == key][:6],
                      "delta", (ball[:3,3]+ball[:3,2]*(d/2000+.00788)-cup[:3,3]).round(5),flush=True)
        failures += row["score"] != 13
        env.scene.monitor = None
    assert not failures, failures
