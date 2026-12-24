"""Test the GiftsPilot tree through the Winter environment and shared controller."""
import sys
from pathlib import Path

import numpy as np

from sorbonne_control import Env
from sorbonne_control.tasks import make
from sorbonne.model import shapes, shape_pose
from sorbonne import winter_fir
from sorbonne.festive import COM, CLEARANCE


def geometry(tree):
    # The visible planter and physical support have identical top and base rings.
    solids = list(shapes(tree))
    assert not tree["fixed"] and solids[0]["type"] == "mesh"
    assert len(solids) == 2 + len(winter_fir.BRANCHES)
    mesh = np.vstack([v for _, v, _ in winter_fir.batches()])
    np.testing.assert_allclose(np.ptp(mesh, axis=0), tree["size"], atol=1e-6)
    support = np.asarray(solids[0]["vertices"])
    np.testing.assert_allclose(support, mesh[:len(support)], atol=1e-7)
    np.testing.assert_allclose(support[:, 2].min(), -COM)
    assert np.count_nonzero(support[:, 2] == -COM) == 4
    for i, ((a, b, r), g) in enumerate(zip(winter_fir.wires(), solids[1:], strict=True)):
        if i:
            assert min(a[2], b[2]) - r > CLEARANCE
        assert g["type"] == "box"
        length = np.linalg.norm(b-a)
        np.testing.assert_allclose(g["size"], [2*r, 2*r, length])
        f = shape_pose(g)
        p = f[:3, 3] + [0., 0., COM]
        d = f[:3, 2] * length/2
        np.testing.assert_allclose([p-d,p+d], [a,b], atol=1e-8)



def main(engine, count, out=None):
    with Env(engine=engine, **({} if out else {"quality": "off"})) as env:
        for seed in range(count):
            task = make("tree", seed)
            tree = task.props()[-1]
            if seed == 0:
                geometry(tree)
            obs = env.reset(task.props())
            task.attach(env)
            if out and seed == 0:
                from PIL import Image

                path = Path(out)
                path.mkdir(parents=True, exist_ok=True)
                for name, rgb in obs["images"].items():
                    Image.fromarray(rgb).save(path / (name + ".jpg"), quality=95, subsampling=0)
            env.advance(60)
            truth = env.scene.truth
            drift = np.linalg.norm(truth["objects"]["tree"]["pose"][:3, 3]
                                   - np.asarray(tree["pose"])[:3, 3])
            contacts = {c["b"] if c["a"] == "tree" else c["a"]
                        for c in truth["contacts"]
                        if "tree" in (c["a"], c["b"]) and c["normal_N"] > 0}
            print(seed, "drift_mm", round(drift * 1000, 3), "tilt_deg",
                  round(np.degrees(task.max_tilt), 3), sorted(contacts), flush=True)
            assert drift < 0.003 and not task.terminal and contacts == {"working_surface"}
            env.scene.monitor = None


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
