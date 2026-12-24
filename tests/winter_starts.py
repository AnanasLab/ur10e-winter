"""Inspect real post-settle states without selecting for visibility or stillness."""
from sorbonne_control.tasks import make
from sorbonne_control import Env
from sorbonne_control.layout import INV, FLOOR
import numpy as np, sys, json

with Env(engine=sys.argv[1], quality="off") as env:
    for i in range(int(sys.argv[2])):
        for mode in ("ornaments", "snowmen"):
            n = (3 + i % 8) if mode == "ornaments" else 1 + i % 5
            w = make(mode, i, count=n, extra=i//8%4)
            env.reset(w.props())
            w.attach(env)
            objects = env.scene.truth["objects"]
            poses = [INV @ objects[s["name"]]["pose"] for s in w.props()
                     if s["form"] not in ("hanger", "topper") and not s["fixed"]]
            xy = np.array([p[:2,3] for p in poses])
            z = np.array([p[2,2] for p in poses])
            assert np.isfinite(poses).all() and not w.active
            assert (xy >= FLOOR[:2]).all() and (xy <= FLOOR[2:]).all()
            row = dict(mode=mode, seed=i, n=n, total=len(z), down=int((z<0).sum()),
                       axis_z=z.round(3).tolist(),score=len(w.active))
            if mode == "ornaments":
                row["star_up"] = float((INV @ objects["star"]["pose"])[2,2])
                assert row["star_up"]>0
            print(json.dumps(row),flush=True)
            env.scene.monitor = None
