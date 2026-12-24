import numpy as np
from arm import ik, DEG, ry


def poses():
    # High oblique and overhead exposures. Wrist centres are separated by ~0.5 m.
    for x, y, z, angle in [
        (-265, 116, 287, 8),
        (298, 116, 287, -8),
        (-154, -42, 312, 24),
        (158, -42, 312, -24),
        (0, 173, 255, 0),
        (0, -79, 274, 0),
    ]:
        q = ik([x, y, z], ry(angle * DEG) @ np.diag([-1, 1, -1]))[0]
        if np.isfinite(q).all():
            yield q
