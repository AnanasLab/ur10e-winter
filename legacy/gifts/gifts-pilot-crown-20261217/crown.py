"""One calibrated wrist exposure above the crown, before the first transfer."""

from dataclasses import replace
import numpy as np
import cv2 as cv
from arm import HOME, INV, Way, fast, ik
from geometry import T, rig
from stand.schedule import check_edge


def overhead(arm, world, q, width):
    goal = world.goal
    if not goal or goal.mode != "tree" or world.moves:
        return
    cam = rig(HOME)["wrist"]
    # Preserve the measured hand-to-camera transform. Move the optical
    # centre, rather than the TCP, onto the estimated vertical axis.
    mount = np.linalg.inv(cam.C) @ INV @ fast(HOME)[0]
    for z in (0.965, 0.935, 0.905, 0.88):
        for dy in (0.0, 0.025, 0.055):
            eye = np.diag([-1.0, 1.0, -1.0, 1.0])
            eye[:3, 3] = [*goal.xy, z]
            eye[1, 3] += dy
            joint = ik(T @ eye @ mount, HOME)
            if joint is None:
                continue
            if np.max(abs(joint - q)) < 0.004:
                return
            step = Way("look", joint, width, width, 0.12)
            if not check_edge(arm, goal, q, width, [step], world.objects):
                return step


def refine_axis(goal, previous, wrist):
    """Fit the vertical axis of the upper crown using calibrated silhouettes."""
    name, camera, mask = wrist
    if camera.C[2, 2] > -0.98 or np.linalg.norm(camera.eye[:2] - goal.xy) > 0.095:
        return
    cs = cv.findContours(mask.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    if not cs:
        return
    c = max(cs, key=cv.contourArea)
    x, y, w, h = cv.boundingRect(c)
    if (
        cv.contourArea(c) < 6500
        or min(x, y, mask.shape[1] - x - w, mask.shape[0] - y - h) < 4
    ):
        return
    rim = camera.xy(c[:, 0], goal.clearance)
    if not np.isfinite(rim).all():
        return
    views = {k: v for k, v in previous.items() if k != "wrist"}
    views.update(
        {k: v for k, v in getattr(goal, "silhouettes", {}).items() if k != "wrist"}
    )
    if len(views) < 2:
        return
    # In the nearly vertical image perspective scales radii, but it does
    # not rotate rays around the eye. Use the robust midpoint of opposing
    # edges as one bearing estimate, independent of the side cameras.
    hull = cv.convexHull(rim.astype("f")).reshape(-1, 2)
    a = np.arange(36) * np.pi / 36
    dirs = np.stack([np.cos(a), np.sin(a)], 1)
    ext = np.einsum("ij,kj->ik", hull, dirs)
    mid = (ext.max(0) + ext.min(0)) / 2
    top = np.linalg.lstsq(dirs, mid, rcond=None)[0]
    # The tip occupies the intersection of side and top masks. Estimate
    # its axis from multiple horizontal sections, not one extremal point.
    xy = goal.xy + np.mgrid[-0.06:0.061:0.004, -0.06:0.061:0.004].reshape(2, -1).T
    levels = np.arange(max(0.20, goal.clearance + 0.05), 0.73, 0.01)
    points = np.column_stack(
        (np.tile(xy, (len(levels), 1)), np.repeat(levels, len(xy)))
    )
    valid = np.ones(len(points), bool)
    for _, cam, binary in [*views.values(), wrist]:
        uv = cam.pixels(points).round().astype(int)
        ok = ((uv >= 0) & (uv < cam.wh)).all(1)
        idx = np.flatnonzero(ok)
        ok[idx] = binary[uv[idx, 1], uv[idx, 0]] > 0
        valid &= ok
    slices = valid.reshape(len(levels), -1)
    centres = [xy[m].mean(0) for m in slices if 12 <= m.sum() < 0.72 * len(xy)]
    if not centres:
        return
    tip = np.median(centres[-9:], axis=0)
    # A bent tip or one long branch must not drag the base away from the
    # triangulated bearings. Bound the update continuously by confidence.
    delta = (0.65 * tip + 0.35 * top) - goal.xy
    updated = goal.xy + delta * (0.65 / (1 + (np.linalg.norm(delta) / 0.025) ** 2))
    return updated, rim


class Survey:
    def __init__(self):
        self.done = False
        self.pending = None
        self.origin = None

    def start(self, planner, world, q, width, seen, log):
        if self.done or world.moves or not world.goal or world.goal.mode != "tree":
            return
        self.done = True
        if "wrist" not in seen.names or not getattr(world.goal, "silhouettes", {}).get(
            "wrist"
        ):
            log("survey_skip", reason="wrist")
            return
        step = overhead(planner.arm, world, q, min(0.14, max(0.0, width)))
        if step is None:
            log("survey_skip", reason="path")
            return
        self.origin = q.copy()
        self.pending = dict(world.goal.silhouettes)
        log(
            "survey_start", centre=world.goal.xy, q=step.q, eye=rig(step.q)["wrist"].eye
        )
        return step

    def depart(self, arm, world, q, width):
        # The direct descent from the crown crosses high branches. Reuse
        # the previous approach pose only if the new silhouette permits it.
        origin, self.origin = self.origin, None
        if origin is None or world.goal is None or np.max(abs(origin - q)) < 0.004:
            return
        width = min(0.14, max(0.0, width))
        step = Way("look", origin, width, width, 0.10)
        if not check_edge(arm, world.goal, q, width, [step], world.objects):
            return step

    def finish(self, world, seen, log):
        before, self.pending = self.pending, None
        if before is None:
            return
        measured = seen.goal
        wrist = getattr(measured, "silhouettes", {}).get("wrist")
        if (
            not wrist
            or not world.goal
            or world.goal.mode != "tree"
            or measured.mode != "tree"
        ):
            log("survey_skip", reason="no contour")
            return
        goal = world.goal
        fit = refine_axis(goal, before, wrist)
        if fit is None:
            log("survey_skip", reason="incomplete silhouette")
            return
        xy, rim = fit
        from canopy import volume

        # Fit one synchronized set. Two near-coaxial wrist rays alone
        # can fabricate a second treetop above all the side fields of view.
        # Earlier poses remain available for the independent clearance check.
        views = dict(measured.silhouettes)
        candidate = replace(goal, xy=xy, rim=rim, profile=None)
        fitted = volume(
            candidate,
            {k: {3: v[2]} for k, v in views.items()},
            {k: v[1] for k, v in views.items()},
        )
        if fitted is None:
            log("survey_skip", reason="no consistent volume")
            return
        log("survey_fit", before=goal.xy, centre=xy, points=len(rim), views=len(views))
        goal.xy, goal.rim, goal.profile = xy, rim, fitted.profile
        goal.hull = None
        goal.survey_xy = xy.copy()
