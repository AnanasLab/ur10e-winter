"""Compare installed geometry to the unadorned Winter fir, never load robot drivers."""

import argparse
from pathlib import Path
import hashlib
import json
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("winter", type=Path, help="Path to the extracted Winter project")
    a = p.parse_args()
    import sorbonne, sorbonne_control
    from sorbonne import winter_fir as model
    from sorbonne.festive import COM, solids
    from sorbonne.paper import surface
    from sorbonne.paper_uv import raster_records

    src = a.winter.resolve()
    for name, digest in model.SOURCE.items():
        file = src / ("sorbonne_control" if name == "winter_layout.py" else "scene/sorbonne") / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Different version of Winter: " + str(file))

    sorbonne.__path__.append(str(src / "scene/sorbonne"))
    sorbonne_control.__path__.append(str(src / "sorbonne_control"))
    from sorbonne import winter, winter_visual
    from sorbonne_control.winter_layout import branches

    limbs, _ = branches(np.random.default_rng(model.SEED), 8)
    ref = dict(form="fir", winter=dict(sockets=np.empty((0, 3)), branches=limbs))
    prop = dict(form="tree", name="tree", size=[0.4, 0.4, 0.52])
    offset = [0.0, 0.0, COM]
    count = 0
    for (c, v, f), (dc, dv, df), record in zip(
        winter_visual.batches(ref), model.batches(), raster_records(prop), strict=True
    ):
        np.testing.assert_array_equal(c, dc)
        np.testing.assert_array_equal(f, df)
        np.testing.assert_allclose(v, dv + offset, atol=1.0e-7, rtol=0)
        np.testing.assert_allclose(record["data"][:, :3], dv[df].reshape(-1, 3), atol=1.0e-7)
        count += len(f)
    n = 0
    for old, new in zip(winter.solids(ref), solids(prop), strict=True):
        if "vertices" in old:
            np.testing.assert_allclose(old["vertices"], np.array(new["vertices"]) + offset, atol=1.0e-8)
            np.testing.assert_array_equal(old["faces"], new["faces"])
        else:
            np.testing.assert_allclose(old["p"], new["p"] + offset, atol=1.0e-8)
            for key in ("size", "q"):
                np.testing.assert_allclose(old[key], new[key])
        n += 1
    mesh = surface(prop)
    np.testing.assert_equal(len(mesh.faces), count)
    print(
        json.dumps(
            dict(
                faces=count,
                solids=n,
                extent_mm=(mesh.extents * 1000).round(2).tolist(),
                primary=len(limbs),
                secondary=len(list(model.boughs())),
                source=model.SOURCE,
            )
        )
    )


if __name__ == "__main__":
    main()
