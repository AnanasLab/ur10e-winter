"""Reference participant. IK for a known layout, no access to the simulator state."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from sorbonne import Q0, table_pose
from sorbonne.model import fk, last


def ik(x, y, z, seed):
    pose = table_pose(x, y, z)
    pose[:3, :3] = pose[:3, :3] @ np.diag([-1, 1, -1])
    links = last(fk(Q0, 160))
    center = 0.5 * sum(links[n + "_inner_finger_pad"][:3, 3] for n in ("left", "right"))
    offset = links["tcp"][:3, :3].T @ (center - links["tcp"][:3, 3])
    pose[:3, 3] -= pose[:3, 0] * offset[0]

    def residual(q):
        tool = fk(q, 160)["tcp"][0]
        rot = Rotation.from_matrix(tool[:3, :3] @ pose[:3, :3].T)
        return np.r_[tool[:3, 3] - pose[:3, 3], rot.as_rotvec()]

    result = least_squares(residual, seed, gtol=1e-10)
    if np.linalg.norm(result.fun) > 1e-6:
        raise ValueError("unreachable waypoint")
    return result.x


up = ik(-0.06, 0.015, 0.122, Q0)
low = ik(-0.06, 0.015, 0.020, up)
across = ik(0.06, 0.015, 0.122, up)
place = ik(0.06, 0.015, 0.028, across)
waypoints = [
    (up, 0.088),
    (low, 0.088),
    (low, 0.0),
    (up, 0.0),
    (across, 0.0),
    (place, 0.0),
    (place, 0.088),
    (across, 0.088),
]
index = 0


def policy(obs):
    global index
    q, width = waypoints[index]
    near = np.max(abs(obs["q"] - q)) < 0.0002 and np.max(abs(obs["dq"])) < 0.005
    if near and (
        obs["gripper_width"] < 0.0502 if width == 0 else obs["gripper_width"] > 0.0875
    ):
        index = min(index + 1, len(waypoints) - 1)
    return waypoints[index]
