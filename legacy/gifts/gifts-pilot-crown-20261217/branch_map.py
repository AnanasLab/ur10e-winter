"""Visual hull in table coordinates. Only background evidence can open a gap."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

STEP = 0.008


class Hull:
    def __init__(self, goal, views):
        # Cover the whole radial envelope, including the highest branches.
        radius = int(np.ceil((goal.canopy + 0.085) / STEP))
        self.origin = np.r_[goal.xy, 0.0] - [radius * STEP, radius * STEP, 0.0]
        shape = (2 * radius + 1, 2 * radius + 1, 97)
        ids = np.indices(shape, dtype=np.int16).reshape(3, -1).T
        points = self.origin + STEP * ids
        rel = points[:, :2] - goal.xy
        r2 = np.einsum("ij,ij->i", rel, rel)
        selected = np.flatnonzero(
            (r2 < (goal.canopy + 0.072) ** 2) & (points[:, 2] > goal.clearance - 0.045) & (r2 > 0.076**2)
        )
        pts = points[selected]
        available = np.zeros(len(pts), np.uint8)
        negative = available.copy()
        wrist = 0
        for name, camera, binary in views:
            wrist += int(name == "wrist")
            mask = cv.dilate(binary, np.ones((5, 5), np.uint8))
            for k in range(0, len(pts), 30000):
                xyz = pts[k : k + 30000]
                uv = camera.pixels(xyz)
                seen = ((uv >= 3) & (uv < camera.wh - 4)).all(1)
                seen &= np.einsum("ij,j->i", xyz - camera.eye, camera.C[:3, 2]) > 0.07
                index = np.flatnonzero(seen)
                x, y = np.rint(uv[index]).astype(int).T
                available[k + index] += 1
                negative[k + index] += mask[y, x] == 0
        # Require two independent lines of sight onto background. Unknown
        # voxels remain occupied. Keep the central support even with thin masks.
        solid = np.ones(len(points), bool)
        solid[selected] = (available < 2) | (negative < 2)
        self.distance = (STEP * distance_transform_edt(~solid.reshape(shape))).astype("f")
        self.wrists = wrist
        self.shape = np.array(shape)

    def blocked(self, xyz, padding):
        cell = np.rint((xyz - self.origin) / STEP).astype(np.int32)
        ok = ((cell >= 0) & (cell < self.shape)).all(1)
        result = np.ones(len(xyz), bool)
        # Round down the available clearance by half the voxel diagonal.
        result[ok] = self.distance[tuple(cell[ok].T)] <= padding + STEP * np.sqrt(3) / 2
        return result


def remember(goal, masks, cameras):
    if goal is None or goal.mode != "tree" or goal.profile is None:
        return
    goal.silhouettes = {}
    for name, raw in masks.items():
        camera = cameras[name]
        mask = np.uint8(raw[3] > 0.38)
        if np.count_nonzero(mask) >= 6500 and hasattr(camera, "pixels"):
            goal.silhouettes[name] = (name, camera, mask)


def refresh(goal, measured):
    """Retain separated wrist baselines only while the tree is stationary."""
    views = getattr(measured, "silhouettes", {})
    if goal.mode != "tree":
        return
    if not views:
        goal.hull = None
        goal.silhouettes = {}
        return
    if np.linalg.norm(goal.xy - measured.xy) > 0.009:
        goal.hull = None
        goal.silhouettes = {}
        goal.wrists = []
        return
    goal.hull = None
    goal.silhouettes = views
    wrist = views.get("wrist")
    saved = getattr(goal, "wrists", [])
    if wrist is not None:
        saved = [v for v in saved if np.linalg.norm(v[1].eye - wrist[1].eye) > 0.055]
        saved.append(wrist)
    goal.wrists = saved[-4:]


def refine(goal):
    views = [v for k, v in getattr(goal, "silhouettes", {}).items() if k != "wrist"]
    views += getattr(goal, "wrists", [])
    if len(views) < 3 or goal.profile is None:
        return
    goal.hull = Hull(goal, views)


def filter_hits(goal, xyz, blocked, pad):
    idx = np.flatnonzero(blocked)
    if not len(idx):
        return blocked
    hull = getattr(goal, "hull", None)
    if hull is not None:
        if hasattr(goal, "tests3d"):
            goal.tests3d += 1
        blocked[idx] = hull.blocked(xyz[idx], pad)
        if hasattr(goal, "cleared") and not blocked.any():
            goal.cleared += 1
        idx = idx[blocked[idx]]
    spots = getattr(goal, "conflicts", None)
    if len(idx) and spots is not None and len(spots) < 1600:
        spots.append(xyz[idx[len(idx) // 2]].copy())
    return blocked
