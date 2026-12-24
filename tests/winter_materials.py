"""Verify the shared Noël visuals and their cache keys without starting Kit."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from sorbonne import Config
from sorbonne.native import Native, vertex_data
from sorbonne.noel import PLASTIC, THREAD_COLORS, linear
from sorbonne.render import Ray
from sorbonne.visual import records, visual_signature
from sorbonne.winter_visual import WHITE, bauble_uv, batches, raster_records
from sorbonne_control.winter_layout import generate


def test():
    big = generate("ornaments", 7, count=3, diameter=80)
    small = generate("ornaments", 7, count=3, diameter=50)
    red, patterned, hanger = big[2], small[3], big[5]
    red["color"] = patterned["color"] = list(PLASTIC)
    red["winter"].update(patterned=False, design=0, white_mount=True)
    patterned["winter"].update(patterned=True, design=0, white_mount=False)
    items = {s["name"]: s for s in (red, patterned, hanger)}
    cfg = Config(robot=False)
    parts = {k: [] for k in items}
    for rec in records(cfg, items):
        if rec["owner"] in parts:
            parts[rec["owner"]].append(rec)
    shell, cap = parts[red["name"]]
    print_shell, print_cap = parts[patterned["name"]]
    (cup,) = parts[hanger["name"]]
    assert shell["diffuse"] == print_shell["diffuse"] == print_cap["diffuse"] == cup["diffuse"] == PLASTIC
    assert cap["diffuse"] == WHITE
    assert all(r["tex"] is None for r in (shell, cap, print_cap, cup))
    assert Path(print_shell["tex"]).name == "00.png" and Path(print_shell["tex"]).is_file()
    assert (print_shell["rough"], print_shell["metal"]) == (.31, .15)
    for design, rgb in THREAD_COLORS.items():
        small_ball = deepcopy(patterned)
        small_ball["winter"].update(design=design)
        small_ball["color"] = list(linear(rgb))
        coating, mount = raster_records(small_ball)
        assert Path(coating["tex"]).name == f"{design:02d}.png" and Path(coating["tex"]).is_file()
        assert (coating["material"], coating["rough"], coating["metal"]) == ("Noel_threaded", .31, .22)
        assert mount["diffuse"] == PLASTIC and mount["material"] == "prop" and mount["tex"] is None
        np.testing.assert_array_equal(coating["data"], print_shell["data"])
    for obj in items.values():
        for rec, (color, v, f) in zip(parts[obj["name"]], batches(obj), strict=True):
            assert rec["diffuse"] == color
            assert np.isfinite(rec["data"]).all()
            np.testing.assert_array_equal(rec["data"][:, :3], v[f].reshape(-1, 3))
    uv = bauble_uv(next(batches(patterned))[2]).reshape(-1, 2)
    np.testing.assert_array_equal(print_shell["data"][:, 6:], uv)
    np.testing.assert_array_equal(vertex_data(print_shell)[:, 7], 1 - uv[:, 1])
    assert np.ptp(uv[:, 0]) == np.ptp(uv[:, 1]) == 1
    default = deepcopy(red)
    del default["winter"]["white_mount"]
    _, default_cap = raster_records(default)
    assert default_cap["diffuse"] == PLASTIC
    np.testing.assert_array_equal(default_cap["data"], cap["data"])

    # Keep sizes, base colours and object names constant across consecutive resets.
    ray = object.__new__(Ray)
    ray.specs = ray.calibration = None
    ray.kit, ray.quality, ray.led = Mock(), "rtx-speed", False
    native = Native(cfg, "mj", False)
    native.load = lambda xml, signature: setattr(native, "signature", signature)
    with patch("sorbonne.native.make") as build, patch("sorbonne.plate.apply"):
        for expected, changes in enumerate(({}, {"white_mount": True}, {"design": 1},
                                            {"phase": .25}, {"patterned": False}), start=1):
            patterned["winter"].update(changes)
            for scene in (items, deepcopy(items)):
                native.reset(scene)
                ray.reset(scene)
            assert ray.kit.call.call_count == build.call_count == expected
            assert native.signature == ray.specs == visual_signature(items)
    print("Noël shell, both cap colours, red hangers, map, UVs and renderer resets OK")


if __name__ == "__main__":
    test()
