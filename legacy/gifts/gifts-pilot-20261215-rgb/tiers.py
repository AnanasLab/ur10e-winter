"""Two-tier packing. Solve a small maximum-weight matching before each pick.

A pair reserves a support and a passenger. It is a preference, since a wrist
route or the latest image can make any preferred pair unavailable.
"""

from functools import lru_cache
import numpy as np
from geometry import hull
from packing import area, support_ok, overlap


class Tiers:
    def __init__(self, world):
        placed = world.bases
        active = world.targets
        self.pairs = {}
        self.reserved = set()
        self.fixed = {o.uid for o in placed}
        self.mode = world.goal.mode
        stations = 5 if self.mode == "tree" else 4
        above = [o for o in placed if o.support > 0.012]
        need = max(0, len(placed) + len(active) - stations - len(above))
        if not need:
            return
        lower = [
            o
            for o in placed
            if o.support <= 0.012 and not any(overlap(o.poly, t.poly) > 1e-6 for t in above)
        ]
        objects = active + lower
        n = len(objects)
        edges = [[] for _ in objects]
        fill = {o.uid: min(1.0, area(o.poly) / max(1e-6, area(hull(o.poly)))) for o in objects}
        for i, b in enumerate(objects):
            for j, t in enumerate(active):
                if i == j:
                    continue
                h = b.height + t.height
                if self.mode == "tree" and h > world.goal.clearance - 0.018:
                    continue
                if t.size[1] > b.size[0] + 0.019:
                    continue
                quality = 0.0
                for a in (b.yaw, b.yaw + np.pi / 2, b.yaw + np.pi / 4, b.yaw - np.pi / 4):
                    if i >= len(active) and self.mode == "ring":
                        if np.linalg.norm(t.at(b.xy, a) - world.goal.xy, axis=1).max() > 0.184:
                            continue
                    quality = max(quality, support_ok(t, a, b.xy, b))
                if quality < 0.685:
                    continue
                # Prefer flat, wide support and a small convex item upstairs.
                # Reserve scarce remaining headroom under the lowest branch.
                sc = 1.35 * quality + 0.36 * fill[b.uid] + 0.48 * fill[t.uid] - 0.8 * t.size[0]
                sc += 0.09 * (b.kind == "box") + 0.19 * (t.kind == "box") + 0.10 * (b.uid in self.fixed)
                if self.mode == "tree":
                    sc -= max(0.0, h - 0.078) * 7.5 + 0.9 * t.height
                edges[min(i, j)].append((max(i, j), sc, b.uid, t.uid))

        @lru_cache(None)
        def pair(mask, left):
            if not left or not mask:
                return (0, 0.0, ())
            i = (mask & -mask).bit_length() - 1
            rest = mask ^ (1 << i)
            best = pair(rest, left)
            for j, s, b, t in edges[i]:
                if rest & (1 << j):
                    count, value, pairs = pair(rest ^ (1 << j), left - 1)
                    best = max(best, (count + 1, value + s, pairs + ((t, b),)))
            return best

        _, self.score, res = pair((1 << n) - 1, need)
        self.pairs = dict(res)
        self.reserved = set(self.pairs.values())

    def priority(self, o):
        if o.uid in self.pairs:
            return -0.46
        if o.uid in self.reserved:
            return 0.12
        return 0.0

    def credit(self, o, d):
        base = self.pairs.get(o.uid)
        if d.bottom:
            if d.base == base:
                return 0.24
            if self.mode == "ring" and d.base in self.reserved:
                return -0.78
            return -0.14 if d.base in self.reserved or o.uid in self.reserved else 0.0
        if base in self.fixed:
            return -0.10
        return 0.0
