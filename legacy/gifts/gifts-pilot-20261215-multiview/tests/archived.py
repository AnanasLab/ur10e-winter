"""Offline adapter for the four calibration screenshots distributed with Gifts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np
from geometry import rig, Q0, T
from sorbonne_control.layout import generate
from sorbonne.festive import outline


def archived(seed, root):
    items = []
    for s in generate(seed=seed):
        P = np.linalg.inv(T) @ s["pose"]
        p = (
            None
            if s["form"] in ["tree", "ring"]
            else (outline(s["form"], tuple(s["size"])) @ P[:2, :2].T + P[:2, 3]).tolist()
        )
        items.append(
            dict(
                form=s["form"],
                size=s["size"],
                poly=p,
                xyz=P[:3, 3].tolist(),
                yaw=float(np.arctan2(P[1, 0], P[0, 0])),
            )
        )
    imgs = {
        k: cv.imread(str(Path(root) / f"{seed:03}-{items[-1]['form']}-{k}.png"))[:, :, ::-1]
        for k in rig(Q0)
    }
    return items, imgs
