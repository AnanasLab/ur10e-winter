"""Measurement association in table coordinates. Keep occluded bases in place."""

from collections import Counter
from dataclasses import replace
import numpy as np
import cv2 as cv
from scipy.optimize import linear_sum_assignment
from geometry import rot, wrap


def partial(old, new, margin=0.009):
    # A visible strip can remain well outside the goal even when the object
    # centre is fully under branches. Never turn that strip into a new box.
    if new.size[0] > 0.92 * old.size[0] and new.size[1] > 0.92 * old.size[1]:
        return False
    p = cv.convexHull(old.poly.astype("f"))
    q = cv.convexHull(new.poly.astype("f"))
    if cv.pointPolygonTest(p, tuple(new.xy), True) < -margin:
        return False
    inside = cv.intersectConvexConvex(p, q)[0]
    return inside > 0.55 * cv.contourArea(q) and cv.contourArea(q) < 0.78 * cv.contourArea(p)


def separate(a, b):
    """Two 30 mm cubes can be closer than the normal association radius."""
    radius = min(0.048, 0.40 * (min(a.size) + min(b.size)))
    return np.linalg.norm(a.xy - b.xy) >= radius and not partial(a, b)


def same_three_faces(old, new):
    """A receding single edge does not move three stationary box faces."""
    if old.kind != "box" or new.kind != "box" or old.views < 3 or new.views > old.views:
        return False
    if abs(old.height + old.support - new.height) > 0.005:
        return False
    if abs(wrap(new.yaw - old.yaw, np.pi / 2)) > 0.07:
        return False
    # Determine which edge moved inward in the coordinates of the old lid.
    p = (new.poly - old.xy) @ rot(old.yaw)
    inset = np.r_[p.min(0) + old.size / 2, old.size / 2 - p.max(0)]
    return np.count_nonzero(abs(inset) < 0.005) == 3 and inset.max() > 0.009


def encloses_axis(poly, xy):
    import cv2 as cv
    return cv.pointPolygonTest(np.asarray(poly, dtype="f"), tuple(map(float, xy)), False) >= 0


def inside(o, g):
    if not g:
        return False
    if g.mode == "tree":
        return np.linalg.norm(o.xy - g.xy) < g.radius - 0.003 and o.support + o.height / 2 <= 0.118
    return np.linalg.norm(o.poly - g.xy, axis=1).max() <= g.radius - 0.0018


class World:
    def __init__(self):
        self.objects = []
        self.goal = None
        self.goal_views = 0
        self.provisional = None
        self.early_frames = 0
        self.improve_view = False
        self.next_id = 0
        self.failures = Counter()
        self.last = {}
        self.failed_grips = {}
        self.regrips = Counter()
        self.failed_routes = {}
        self.hidden = set()
        self.tentative = {}
        self.displaced = set()
        self.moves = 0
        self.slides = Counter()
        self.pending_relay = None
        self.pending_nudge = None
        self.slide_result = None
        self.progress = 0

    def add(self, obj):
        obj.uid = self.next_id
        self.next_id += 1
        self.objects.append(obj)

    @property
    def bases(self):
        return [o for o in self.objects if inside(o, self.goal)]

    @property
    def active(self):
        return [o for o in self.objects if not inside(o, self.goal)]

    @property
    def packed(self):
        # An empty view (or a missing goal) is never a successful attempt.
        return bool(self.goal and self.objects) and not self.active

    @property
    def targets(self):
        # An occluded track is still an obstacle. After a lost grasp its old
        # coordinates are no longer a usable pickup until they are reobserved.
        from packing import overlap

        raised = [b for b in self.objects if b.support > 0.008]
        return [
            o
            for o in self.active
            if (o.uid not in self.hidden or (o.uid not in self.displaced and o.support < 0.008))
            and not any(
                abs(b.support - o.height - o.support) < 0.012
                and b.uid != o.uid
                and overlap(o.poly, b.poly) > 1e-6
                for b in raised
            )
        ]

    def penalty(self, obj):
        return min(1.5, self.failures[obj.uid] * 0.3) + (0.65 if obj.uid in self.hidden else 0.0)

    def tried(self, o, g, d):
        # Unchanged contacts stay excluded until the item actually moves.
        for old in self.failed_grips.get(o.uid, []):
            if abs(wrap(old.yaw - g.yaw)) < 0.095 and np.linalg.norm(old.offset - g.offset) < 0.008:
                return True
        for yaw, dest in self.failed_routes.get(o.uid, []):
            if abs(wrap(yaw - g.yaw)) < 0.095 and np.linalg.norm(dest - d.xy) < 0.030:
                return True
        return False

    def predict(self, plan, placed=True, cause=None):
        self.moves += 1
        self.pending_nudge = None
        self.pending_relay = getattr(plan, "follow", None) if placed else None
        if getattr(plan, "method", None) == "slide":
            self.slides[plan.obj.uid] += 1
        obj = plan.obj
        k = obj.uid
        if not placed:
            self.failures[k] += 1
            if cause == "blocked":
                self.failed_routes.setdefault(k, []).append((plan.grip.yaw, plan.drop.xy))
            else:
                self.displaced.add(k)
                self.hidden.add(k)
                self.failed_grips.setdefault(k, []).append(plan.grip)
            return
        self.displaced.discard(k)
        self.failed_routes.pop(k, None)
        if plan.drop.staging:
            self.regrips[k] += 1
            self.failed_grips.pop(k, None)
        p = plan.expected
        a = plan.drop.yaw
        new = replace(obj, xy=p, poly=obj.at(p, a), yaw=a, support=plan.drop.bottom)
        self.objects = [new if o.uid == k else o for o in self.objects]
        self.last = dict(plan=plan, id=k)
        if (self.goal and self.goal.mode == "tree" and new.kind == "box"
                and getattr(plan, "method", None) != "slide"
                and not plan.drop.staging and not self.pending_relay
                and new.support <= 0.005 and not self.slides[k]
                and 0.149 <= np.linalg.norm(new.xy-self.goal.xy) <= 0.25):
            self.pending_nudge = new

    def update(self, obs):
        self.slide_result = None
        self.improve_view = False
        if obs.goal is not None:
            measured = obs.goal
            available = len(obs.names)
            if self.goal is None:
                self.goal = measured
                self.goal_views = available
            elif measured.mode == self.goal.mode:
                # Carry forward the least obscured tree measurement. After a few
                # placements, presents mask the lower rim in the oblique views.
                # Reconstruct it again if the tree moves, or if a new camera
                # becomes available before the first placement.
                shift = np.linalg.norm(measured.xy - self.goal.xy)
                moved = shift > 0.009 and (available >= self.goal_views or shift > 0.026)
                if moved and measured.mode == "tree" and self.moves:
                    # When an oblique view is lost, a covered strip of the
                    # lower rim can move the fitted axis by several cm.
                    # Confirm a jump in a second observation, or immediately
                    # when all views show a large displacement.
                    repeat = (
                        self.provisional is not None
                        and np.linalg.norm(measured.xy - self.provisional) < 0.012
                    )
                    moved = repeat or (available >= 4 and shift > 0.026)
                    self.provisional = None if moved else measured.xy.copy()
                else:
                    self.provisional = None
                wider = (
                    measured.mode == "tree" and measured.views > self.goal.views and shift < 0.014
                )
                if moved or wider or (not self.moves and available > self.goal_views):
                    self.provisional = None
                    self.goal = measured
                    self.goal_views = available
                elif shift < 0.009 and (available >= self.goal_views or measured.mode == "ring"):
                    self.goal.xy = 0.84 * self.goal.xy + 0.16 * measured.xy
        if not self.goal:
            return
        if self.goal.mode == "tree" and obs.goal is not None and obs.goal.mode == "tree":
            from branch_map import refresh

            refresh(self.goal, obs.goal)
        # On a cold start two silhouettes can leave a volume that extends
        # far behind the observed branch. Give the remaining fresh streams
        # two more exposures before the first approach. Never wait forever
        # for a third silhouette or invalidate a good two-view track.
        if (
            not self.moves
            and self.goal.mode == "tree"
            and self.goal.views == 2
            and len(obs.names) > 2
        ):
            self.early_frames += 1
            self.improve_view = self.early_frames <= 2
        # A low object enclosing the tree axis would intersect the trunk.
        # The planter may look like an extra rectangular package in side views.
        candidates = obs.gifts
        if self.goal.mode == "tree":
            candidates = [
                o for o in candidates
                if o.support > 0.012 or np.linalg.norm(o.xy - self.goal.xy) > 0.040
                or not (encloses_axis(o.poly, self.goal.xy)
                        or (o.kind == "contour" and o.views <= 2 and o.confidence < 0.38
                            and o.height < 0.025))
            ]
        new = sorted(candidates, key=lambda g: -(g.confidence + 0.045 * g.views))
        if not self.objects:
            for o in new:
                if o.confidence > 0.12 or o.views >= 2:
                    self.add(o)
            return
        old = self.objects
        cost = np.empty((len(old), len(new)))
        for i, a in enumerate(old):
            for j, b in enumerate(new):
                dist = np.linalg.norm(a.xy - b.xy)
                dim = np.linalg.norm(a.size - b.size)
                dz = abs(a.height + a.support - b.height)
                val = dist + min(0.055, dim) * 0.6 + min(0.065, dz) * 0.8
                if a.uid == self.last.get("id"):
                    plan = self.last["plan"]
                    val = min(
                        val,
                        np.linalg.norm(plan.obj.xy - b.xy) + 0.017 + dim * 0.5,
                        np.linalg.norm(plan.drop.xy - b.xy) + 0.013 + dim * 0.5,
                    )
                cost[i, j] = val
        # Allow tracks to stay unmatched. A newly visible gift must not
        # force a chain of wrong assignments when an old one is occluded.
        rows, cols = linear_sum_assignment(np.minimum(cost, 0.116))
        used = set()
        seen = set()
        for i, j in zip(rows, cols):
            a, b = old[i], new[j]
            if cost[i, j] > 0.115:
                continue
            used.add(j)
            # Stacked lids can produce one merged detection. Keep the
            # measured size of each rigid package from before staging.
            pending = getattr(self, "pending_relay", None)
            if (
                pending
                and pending.obj.uid == a.uid
                and a.support > 0.008
                and np.linalg.norm(b.xy - a.xy) < 0.024
            ):
                if abs(b.height - a.support - a.height) > 0.013:
                    continue
                yaw = a.yaw
                if b.kind == "box" and np.linalg.norm(a.size - b.size) < 0.012:
                    yaw += wrap(b.yaw - a.yaw)
                b = replace(a, xy=b.xy, poly=a.at(b.xy, yaw), yaw=yaw, views=b.views)
                old[i] = b
                seen.add(a.uid)
                continue
            # A rigid cuboid cannot be flatter than its shortest dimension
            # even if it rotates onto a different face. During a weak view
            # retain the previous estimate for a nearby, untouched box.
            if (
                a.kind == b.kind == "box"
                and a.support < 0.004
                and a.views >= 3
                and b.views <= 2
                and a.uid not in self.displaced
                and a.uid != self.last.get("id")
                and b.height < min(*a.size, a.height) - 0.014
                and np.linalg.norm(a.xy - b.xy) < 0.65 * min(a.size)
                and np.linalg.norm(a.size - b.size) < 0.016
            ):
                continue
            in_goal = inside(a, self.goal)
            if (
                a.uid not in self.displaced
                and a.uid != self.last.get("id")
                and same_three_faces(a, b)
            ):
                seen.add(a.uid)
                continue
            # Occlusion can remove most of a top face, particularly after stacking.
            # Once carried onto a support, a narrow exposed strip should
            # never replace the known footprint, even if the fitted centre
            # of the tree crosses our scoring margin.
            if partial(a, b) and (
                in_goal
                or a.support > 0
                or min(b.size / a.size) < 0.52
                or b.confidence < a.confidence + 0.02
                # A short visible arc near the wall can fit its own height
                # more precisely than the full outline. Keep the wider
                # observation if the rigid object hasn't been picked up.
                or (
                    a.uid not in self.displaced
                    and a.uid != self.last.get("id")
                    and a.views >= 3
                    and b.views <= a.views
                    and abs(a.height - b.height) < 0.005
                    and np.linalg.norm(a.xy - b.xy) < 0.035
                )
            ):
                continue
            if in_goal and self.goal.mode == "ring":
                # A visible crescent below another lid can be outside the
                # predicted outline due to perspective. Keep the rigid base
                # if a higher item is still supported by it and the new
                # shape is inconsistent with its previous measurement.
                if (
                    b.views <= 2
                    and b.confidence < 0.38
                    and np.linalg.norm(b.size - a.size) > 0.024
                    and any(
                        t is not a
                        and t.support > 0
                        and abs(t.support - a.height - a.support) < 0.009
                        and np.linalg.norm(t.xy - a.xy) < 0.035
                        for t in old
                    )
                ):
                    continue
            if in_goal and self.goal.mode == "tree":
                if b.views < 2 or np.linalg.norm(b.size - a.size) > 0.020:
                    continue
                distance = np.linalg.norm(a.xy - b.xy)
                # A strip spanning a neighbouring lid can be associated with
                # a hidden object. A shape change plus a large jump needs a
                # well resolved observation before selecting it for pickup.
                inconsistent = a.kind != b.kind or abs(a.support + a.height - b.height) > 0.009
                if distance > 0.032 and inconsistent and b.views <= 2 and b.confidence < 0.4:
                    continue
                pushed = (a.uid == self.last.get("id")
                          and getattr(self.last["plan"], "method", None) == "slide")
                if pushed and inconsistent:
                    continue
                if not pushed and distance < 0.022 and np.linalg.norm(b.xy - self.goal.xy) < 0.21:
                    seen.add(a.uid)
                    continue
            if in_goal and a.support > 0 and abs(b.height - (a.height + a.support)) > 0.022:
                continue
            if (
                in_goal
                and np.linalg.norm(a.xy - b.xy) < 0.025
                and ((b.views < 2 and not a.support) or np.linalg.norm(b.size - a.size) > 0.018)
            ):
                continue
            seen.add(a.uid)
            if (
                np.linalg.norm(b.xy - a.xy) < 0.005
                and abs(b.height - (a.height + a.support)) < 0.005
                and a.kind == b.kind
            ):
                # Reuse shape when views agree on motion, not when a new hypothesis is much stronger.
                if (
                    b.confidence < a.confidence + 0.045
                    and a.uid != self.last.get("id")
                    and len(b.edge_views) <= len(a.edge_views)
                ):
                    continue
            if np.linalg.norm(b.xy - a.xy) > 0.013 or (
                a.kind != "round" and abs(wrap(b.yaw - a.yaw)) > 0.27
            ):
                self.failed_grips.pop(a.uid, None)
                self.failed_routes.pop(a.uid, None)
            b.uid = a.uid
            if a.support > 0 and b.height > a.height + 0.014:
                b.support = a.support
                b.height = max(0.014, b.height - b.support)
            if (
                a.uid == self.last.get("id")
                and not inside(b, self.goal)
                and not self.last["plan"].drop.staging
            ):
                self.failures[a.uid] += 1
                if np.linalg.norm(self.last["plan"].obj.xy - b.xy) < 0.025:
                    self.failed_grips.setdefault(a.uid, []).append(self.last["plan"].grip)
            old[i] = b
        fresh = [
            (j, b)
            for j, b in enumerate(new)
            if j not in used
            and b.confidence >= 0.29
            and b.views >= 2
            and all(separate(a, b) for a in old)
        ]
        # A dropped gift may land far from both ends of a transfer. An
        # unrelated stationary track behind an occluder must keep its ID.
        for j, b in fresh:
            missing = [
                (np.linalg.norm(a.size - b.size) + abs(a.height - b.height), i)
                for i, a in enumerate(old)
                if a.uid not in seen and (a.uid == self.last.get("id") or a.uid in self.displaced)
            ]
            if missing:
                d, i = min(missing)
                if d < 0.046:
                    b.uid = old[i].uid
                    old[i] = b
                    seen.add(b.uid)
                    used.add(j)
                    self.failed_grips.pop(b.uid, None)
                    self.failed_routes.pop(b.uid, None)
        # A dropped item can land on edge. Reassociate without requiring the
        # previous footprint if just one lost track and one coherent new object remain.
        missing = [
            (i, a.uid) for i, a in enumerate(old) if a.uid in self.displaced and a.uid not in seen
        ]
        extra = [
            (j, b)
            for j, b in fresh
            if j not in used
            and b.views >= 3
            and all(np.linalg.norm(a.xy - b.xy) > 0.055 for a in old)
        ]
        if len(missing) == 1 and len(extra) == 1:
            i, uid = missing[0]
            j, b = extra[0]
            if np.linalg.norm(old[i].xy - b.xy) < 0.4:
                b.uid = uid
                used.add(j)
                old[i] = b
                seen.add(uid)
                self.failed_grips.pop(uid, None)
                self.failed_routes.pop(uid, None)
        # A weak stereo match may place a new object *inside* a known box.
        # Keep it as an obstacle unless the box is independently reobserved
        # twice and the new overlapping object is never seen again.
        from packing import overlap, area
        for uid, (owner, missing_count) in list(self.tentative.items()):
            if uid in seen or uid == self.last.get("id") or owner == self.last.get("id"):
                del self.tentative[uid]
                continue
            if owner not in seen:
                continue
            base = next((o for o in old if o.uid == owner), None)
            ghost = next((o for o in old if o.uid == uid), None)
            if (not base or not ghost or base.views < 3 or
                    overlap(base.poly, ghost.poly) < 0.18 * area(ghost.poly)):
                del self.tentative[uid]
            elif missing_count:
                old[:] = [o for o in old if o.uid != uid]
                del self.tentative[uid]
            else:
                self.tentative[uid] = (owner, 1)
        # Only after both recovery passes may a new detection get a new ID.
        for j, b in fresh:
            if j not in used and all(separate(a, b) for a in old):
                self.add(b)
                if (self.goal.mode == "tree" and b.views == 2 and b.confidence < 0.38
                        and not b.edge_views and not b.support and not inside(b, self.goal)):
                    for a in old:
                        if (a.uid in seen and not a.support and a.kind == "box"
                                and a.views >= 3 and a.confidence > 0.6
                                and overlap(a.poly, b.poly) > 0.18 * area(b.poly)):
                            self.tentative[b.uid] = (a.uid, 0)
                            break
                seen.add(b.uid)
        self.hidden = {a.uid for a in old if a.uid not in seen}
        self.displaced.difference_update(seen)
        last = self.last.get("plan")
        if getattr(last, "method", None) == "slide":
            uid = last.obj.uid
            after = next((o for o in old if o.uid == uid and uid in seen), None)
            radius = np.linalg.norm(last.obj.xy - self.goal.xy)
            self.slide_result = dict(uid=uid, before=radius, after=None, gain=None)
            if (after and after.kind == "box" and after.views >= 2
                    and np.linalg.norm(after.size-last.obj.size) <= 0.020
                    and abs(after.height-last.obj.height) <= 0.010):
                measured = np.linalg.norm(after.xy-self.goal.xy)
                self.slide_result.update(after=measured, gain=radius-measured)
        self.last = {}
