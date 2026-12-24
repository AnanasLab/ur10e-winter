"""Dump deterministic demonstration layouts in cm for the standalone viewer."""

import json, sys
from sorbonne_control.layout import INV, generate
from scipy.spatial.transform import Rotation


def coords(t):
    m = INV @ t
    return [
        *list((100 * m[:2, 3]).round(5)),
        round(Rotation.from_matrix(m[:3, :3]).as_euler("xyz", degrees=True)[-1], 4),
    ]


all_layouts = []
for k in range(12):
    pair = {}
    for mode in ("tree", "ring"):
        ss = generate(mode, k, demo=True)
        pair[mode] = dict(
            center=coords(ss[-1]["pose"])[:2],
            start=[coords(s["pose"]) for s in ss[:-1]],
            grams=[round(s["mass"] * 1e3) for s in ss[:-1]],
            bands=[s["ribbon"] is not None for s in ss[:-1]],
        )
    all_layouts.append(pair)
print(json.dumps(all_layouts))
