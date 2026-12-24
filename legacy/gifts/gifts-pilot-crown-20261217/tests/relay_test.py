"""Regrasp and push regression, no camera or robot required."""

import time
import unittest
from dataclasses import replace
import numpy as np
from relay_twin import scene, pair
from perception import Observation
from plan import Planner
from relay import pedestal
from slide import slide, track


class Relay(unittest.TestCase):
    def setUp(self):
        self.world, self.q, self.width = scene()
        self.p = Planner()
        self.p.arm.guard.stand_margin = 0.003
        self.addCleanup(self.p.close)

    def test_push_avoids_ring_and_obstruction(self):
        w = self.world
        p = slide(self.p, w, self.q, self.width, time.monotonic() + 3.0)
        self.assertIsNotNone(p)
        self.assertEqual(p.method, "slide")
        self.assertTrue(all(n.phase not in ("grip", "release") for n in p.steps))
        v = p.obj.xy - p.expected
        a = np.arctan2(v[1], v[0])
        blocker = replace(p.obj, poly=p.obj.poly - v * 0.5, xy=p.obj.xy - v * 0.5)
        self.assertIsNone(
            track(p.obj, w.goal, [blocker], a, np.linalg.norm(p.expected - w.goal.xy))
        )
        w.goal.mode = "ring"
        for f in (slide, pedestal):
            self.assertIsNone(f(self.p, w, self.q, self.width, time.monotonic() + 1.0))

    def test_edge_followup_measured_pose(self):
        from slide import bring_to_edge

        w, q, width = scene(True)
        first = bring_to_edge(self.p, w, q, width, time.monotonic() + 5.0)
        self.assertEqual(first.method, "edge")
        self.assertEqual(first.follow.method, "slide")
        w.predict(first)
        moved = next(b for b in w.objects if b.uid == first.obj.uid)
        delta = np.array([0.002, -0.002])
        w.update(Observation([replace(moved, xy=moved.xy + delta, poly=moved.poly + delta)], None))
        push = self.p.choose(w, q, first.grip.open, budget=3.0)
        self.assertEqual(push.method, "slide")
        np.testing.assert_allclose(push.obj.xy, first.expected + delta)
        self.assertLess(np.linalg.norm(push.expected - w.goal.xy), w.goal.radius)

    def stage(self):
        w = self.world
        pair(w, 0)
        plan = pedestal(self.p, w, self.q, self.width, time.monotonic() + 4.0)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.method, "pedestal")
        self.assertEqual(plan.follow.side_pitch, 90)
        self.assertEqual(plan.drop.base, 0)
        w.predict(plan, True)
        self.assertEqual([o.uid for o in w.targets], [1])
        return w.objects

    def test_stacked_lid(self):
        base, top = self.stage()
        w = self.world
        dx = np.array([0.001, -0.001])
        lid = replace(
            top, xy=top.xy + dx, poly=top.poly + dx, height=top.height + top.support, support=0
        )
        w.update(Observation([lid], None))
        self.assertEqual([o.uid for o in w.targets], [1])
        self.assertAlmostEqual(w.targets[0].support, base.height)
        self.assertAlmostEqual(w.targets[0].height, top.height)
        follow = self.p.choose(w, self.q, 0.076, budget=4.0)
        self.assertIsNotNone(follow)
        self.assertEqual(follow.method, "horizontal")
        self.assertLessEqual(np.linalg.norm(follow.obj.xy - lid.xy), 1e-6)
        w.predict(follow, True)
        self.assertEqual([o.uid for o in w.targets], [0])

    def test_obscured_box_cannot_flatten(self):
        from relay_twin import box

        w = self.world
        a = box([-0.524, 0.018], 0.054, 0.052, 0.062, 0)
        w.objects = [a]
        b = box([-0.502, 0.032], 0.058, 0.057, 0.008, 0)
        b.views = 2
        w.update(Observation([b], None))
        self.assertAlmostEqual(w.objects[0].height, 0.062)
        self.assertEqual(w.hidden, {0})
        c = box([-0.504, 0.033], 0.062, 0.054, 0.052, 0)
        w.update(Observation([c], None))
        self.assertAlmostEqual(w.objects[0].height, 0.052)
        self.assertFalse(w.hidden)

    def test_occluded_top_does_not_expose_support(self):
        base, _ = self.stage()
        self.world.update(Observation([replace(base)], None))
        self.assertFalse(self.world.targets)
        self.assertFalse(self.world.packed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
