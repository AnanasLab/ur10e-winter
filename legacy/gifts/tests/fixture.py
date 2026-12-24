"""A hand-specified six-gift stack for testing scoring only."""

from sorbonne_control.layout import INV, DEMO, pose
import numpy as np


def fixture(mode, ss):
    xy = (INV @ ss[-1]["pose"])[:2, 3]
    result = []
    for d, s in zip(DEMO, ss[:-1]):
        x, y, ang, h = (d[mode] + [0])[:4]
        result.append(
            pose(
                x * 0.01 + xy[0],
                y * 0.01 + xy[1],
                h * 0.01 + s["size"][2] / 2 + 0.00025 + 0.00045 * (h > 0),
                np.deg2rad(ang),
            )
        )
    return result
