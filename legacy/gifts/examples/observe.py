"""Receive the four synchronized views, move the jaws slightly and finish."""

import numpy as np


SHAPES = {
    "wrist": (720, 1280, 3),
    "shoulder_down": (1080, 1920, 3),
    "left": (800, 1280, 3),
    "right": (800, 1280, 3),
}


def policy(obs):
    images = obs["images"]
    if images:
        assert images.keys() == SHAPES.keys()
        for name, image in images.items():
            assert image.shape == SHAPES[name] and image.dtype == np.uint8
        assert obs["image"] is next(iter(images.values()))
        assert obs["q_image"].shape == (6,) and obs["image_age"] >= 0
    else:
        assert obs["image"] is obs["q_image"] is obs["image_age"] is None
    if obs["time"] >= 0.5:
        return {"finish": True}
    return obs["q"], 0.06
