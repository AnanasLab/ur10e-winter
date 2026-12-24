"""Observed 3D occupancy of the tree. Large voids under the branches stay free."""

import cv2 as cv
import numpy as np


def reconstruct(goal, maps, cams):
    # Polar table of radial extents by azimuth and height. Carve the visual hull
    # with the available silhouettes. The geometry is independent of tree species.
    angles = np.arange(48) * np.pi / 24
    heights = np.arange(0.0, 0.741, 0.01)
    radii = np.arange(0.0, 0.391, 0.008)
    x = goal.xy[0] + np.cos(angles)[None, :, None] * radii
    y = goal.xy[1] + np.sin(angles)[None, :, None] * radii
    grid = np.stack(np.broadcast_arrays(x, y, heights[:, None, None]), axis=-1).reshape(-1, 3)
    seen = np.zeros(len(grid), np.uint8)
    votes = np.zeros_like(seen)
    for k, mp in maps.items():
        m = cv.dilate((mp[3] > 0.43).astype("uint8"), np.ones((7, 7), "uint8"))
        if np.count_nonzero(m) < 6500:
            continue
        camera = cams[k]
        for start in range(0, len(grid), 16000):
            sample = grid[start : start + 16000]
            uv = camera.pixels(sample)
            ok = np.all((uv >= 0) & (uv < camera.wh - 1), axis=1)
            ok &= np.einsum("ij,j->i", sample - camera.eye, camera.C[:3, 2]) > 0.055
            i = np.flatnonzero(ok)
            u, v = np.rint(uv[i]).astype(int).T
            seen[i + start] += 1
            votes[i + start] += m[v, u]
    valid = (seen >= 2) & (votes >= seen)
    surf = (valid.reshape(len(heights), len(angles), -1) * radii).max(axis=2)
    # The base occludes its own back edge. Keep it as a static obstacle.
    surf[: int(goal.clearance * 100) + 2] = np.maximum(surf[: int(goal.clearance * 100) + 2], 0.055)
    # Limit outliers from highlights in one or more views.
    # Rays from above can hide the underside. They bound wrist access, but
    # do not override the independent observed lower rim measurement.
    surf = np.minimum(surf, goal.canopy + 0.04)
    surf = cv.dilate(np.pad(surf, ((0, 0), (1, 1)), mode="wrap"), np.ones((3, 3), "uint8"))[:, 1:-1]
    return surf


def volume(goal, silhouettes, cams):
    """Discard inconsistent bearings when they intersect in empty space.

    The reconstructed crown should extend above the measured lower rim.
    Thin slivers from a partly visible lid must not displace the last
    supported estimate when the available camera set changes.
    """
    profile = reconstruct(goal, silhouettes, cams)
    crown = profile[int(goal.clearance * 100) + 2 :]
    if np.count_nonzero(crown.mean(axis=1) > 0.055) >= 8:
        goal.profile = profile
        return goal


class CrownViews:
    """Accumulate registered silhouettes of the stationary crown during one session.

    Each retained mask keeps the original camera transform, even when the new
    wrist pose differs. Nothing from these exposures is used for movable gifts.
    """

    def __init__(self):
        self.last = None
        self.slots = {}
        self.frame = 0

    def combine(self, goal, masks, cams):
        from perception import tree

        self.frame += 1
        if goal is None:
            return
        if goal.mode != "tree":
            self.slots.clear()
            self.last = None
            return goal
        if self.last is None or np.linalg.norm(goal.xy - self.last) > 0.014:
            self.slots.clear()
        self.last = goal.xy.copy()
        present = set()
        for k, m in masks.items():
            mask = np.uint8(m[3] > 0.5)
            if np.count_nonzero(mask) >= 6500:
                self.slots[k] = (self.frame, {3: mask}, cams[k])
                present.add(k)
        recent = {k: v for k, v in self.slots.items() if self.frame - v[0] <= 4}
        if len(recent) <= len(present):
            return goal
        silhouettes = {k: v[1] for k, v in recent.items()}
        calibrated = {k: v[2] for k, v in recent.items()}
        fitted = tree(silhouettes, calibrated)
        if fitted and fitted.views > goal.views and np.linalg.norm(fitted.xy - goal.xy) < 0.014:
            if (
                abs(fitted.clearance - goal.clearance) < 0.032
                and abs(fitted.canopy - goal.canopy) < 0.026
            ):
                combined = volume(fitted, silhouettes, calibrated)
                if combined is not None:
                    return combined
        return goal


def complete_silhouette(goal, maps, images, cams):
    """Repair partial segmentations using a separate foreground estimate.

    On a surface with little contrast a network may find only the lit side
    of a branch. Bearings of two such fragments can still intersect. Look for
    a more complete colour component that contains those same fragments
    across views and is itself consistent at several heights in 3-D.
    """
    regions = {}
    fragmented = False
    for k, mp in maps.items():
        mask = np.uint8(mp[3] > 0.5)
        cs = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        if not cs:
            continue
        c = max(cs, key=cv.contourArea)
        area = cv.contourArea(c)
        if area < 6500:
            continue
        hull = cv.contourArea(cv.convexHull(c))
        if k != "wrist" and (area < 0.83 * hull or area < 0.73 * cv.countNonZero(mask)):
            fragmented = True
        regions[k] = (mask, c)
    if not fragmented:
        return goal, maps

    alternative, filled = broad_foreground(images, cams)
    if alternative is None:
        return goal, maps
    support = 0
    extension = False
    for k, (mask, c) in regions.items():
        if k not in filled:
            continue
        main = cv.drawContours(np.zeros_like(mask), [c], -1, 1, -1) & mask
        n = cv.countNonZero(main)
        other = filled[k][3]
        if cv.countNonZero(main & other) < 0.72 * n:
            continue
        support += 1
        if k != "wrist" and cv.countNonZero(other) > 1.20 * n:
            extension = True
    if extension and support >= max(2, len(regions) - 1):
        repaired = volume(alternative, filled, cams)
        if repaired is not None:
            return repaired, filled
    return goal, maps


def broad_foreground(images, cams):
    """Recover an untextured crown from multi-view colour and physical size.

    The colour is estimated from these frames. Require a wide, elevated object
    seen at the same 3-D position from independent viewpoints. The same
    silhouette triangulation and carving as for the learned masks apply.
    """
    from perception import tree
    from geometry import bounds

    if len(images) < 2:
        return None, None
    required = 3 if len(images) >= 4 else 2
    channels = {}
    hist = np.zeros(180)
    for k, img in images.items():
        hsv = cv.cvtColor(img[::2, ::2], cv.COLOR_RGB2HSV)
        h, s, v = cv.split(hsv)
        chromatic = (s >= 56) & (v >= 29)
        channels[k] = (h, chromatic, img.shape[:2])
        hist += np.bincount(h[chromatic], minlength=180) / h.size
    hist = sum(np.roll(hist, i) for i in range(-5, 6))
    for _ in range(4):
        centre = int(np.argmax(hist))
        if hist[centre] < 0.035:
            break
        delta = abs((np.arange(180) - centre + 90) % 180 - 90)
        hist[delta <= 14] = 0.0
        outlines = {}
        for k, (h, valid, shape) in channels.items():
            bw = (valid & (delta[h] <= 8)).astype("uint8")
            if np.count_nonzero(bw) < 0.012 * bw.size:
                continue
            # Remove small attachments and fill sparse holes inside the crown.
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
            bw = cv.morphologyEx(bw, cv.MORPH_OPEN, kernel)
            bw = cv.morphologyEx(bw, cv.MORPH_CLOSE, kernel)
            cs = cv.findContours(bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
            if not cs:
                continue
            contour = max(cs, key=cv.contourArea)
            if not 0.012 * bw.size < cv.contourArea(contour) < 0.49 * bw.size:
                continue
            keep = cv.drawContours(np.zeros_like(bw), [contour], -1, 1, -1)
            outlines[k] = {3: cv.resize(keep, shape[::-1], interpolation=cv.INTER_NEAREST)}
        if len(outlines) < required or len(set(outlines) - {"wrist"}) < 2:
            continue
        goal = tree(outlines, cams)
        if not goal or not 0.126 < goal.canopy < 0.325 or not 0.060 < goal.clearance < 0.205:
            continue
        if np.any(goal.xy < bounds[:2] + 0.115) or np.any(goal.xy > bounds[2:] - 0.115):
            continue
        # Back-project a small vertical column, well above graspable lids.
        circles = np.array([[0.0, 0.0], [0.03, 0], [-0.03, 0], [0, 0.03], [0, -0.03]])
        xy = np.tile(circles + goal.xy, (3, 1))
        z = np.repeat([0.19, 0.24, 0.29], 5)
        support = 0
        for k, m in outlines.items():
            uv = np.rint(cams[k].project(xy, z)).astype(int)
            use = ((uv >= 0) & (uv < cams[k].wh)).all(axis=1)
            support += int(np.count_nonzero(m[3][uv[use, 1], uv[use, 0]]) >= 11)
        if support >= required:
            return goal, outlines
    return None, None
