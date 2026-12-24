"""IK for the scripted examples only."""

from sorbonne_control.layout import pose, TABLE
from sorbonne.model import fk, last
from sorbonne_control.control import poses, target
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import numpy as np


def solve(x, y, z, yaw, width, q0, tilt=0.0):
    t = pose(x, y, z, yaw)
    t[:3, :3] = (
        TABLE[:3, :3]
        @ R.from_euler("y", -tilt).as_matrix()
        @ R.from_euler("z", yaw).as_matrix()
        @ np.diag([-1, 1, -1])
    )
    f = poses(target(q0, width))
    centre = (
        f["left_inner_finger_pad"][:3, 3] + f["right_inner_finger_pad"][:3, 3]
    ) / 2
    offset = f["tcp"][:3, :3].T @ (centre - f["tcp"][:3, 3])
    t[:3, 3] -= t[:3, :3] @ offset

    def residual(q):
        p = last(fk(q, 100))["tcp"]
        return np.r_[
            p[:3, 3] - t[:3, 3], R.from_matrix(p[:3, :3] @ t[:3, :3].T).as_rotvec()
        ]

    a = least_squares(residual, q0, max_nfev=36)
    if np.linalg.norm(a.fun) > 1e-5:
        raise ValueError("IK")
    return a.x
