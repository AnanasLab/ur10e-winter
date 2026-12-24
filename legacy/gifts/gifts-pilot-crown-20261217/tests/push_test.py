"""Slide selection and station behaviour without the robot."""
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm import HOME
from geometry import rect
from nudge import after_release
from packing import Drop, Grip
from perception import Gift, Goal, Observation
from plan import Plan, Planner
from slide import prefer_slide, slide
from station import session
from world import World


def box(xy, size=(.092, .068), h=.024, yaw=-.35, uid=0):
    p, size = np.array(xy), np.array(size)
    return Gift(p, rect(p, size, yaw), h, yaw, size, "box", .81, 3, uid)


def carry(o):
    dest = np.array([.151, -.104])
    return Plan(o, Grip(0., .068, np.zeros(2), 0.), Drop(dest, o.yaw), [], dest)


class Push(unittest.TestCase):
    def setUp(self):
        self.w = World()
        # Measured 75 x 48 radial profile from the stand after a release.
        # With no profile the conservative fallback is a solid cylinder.
        with np.load(Path(__file__).with_name("push_profile.npz")) as d:
            self.w.goal = Goal("tree", d["xy"], clearance=float(d["clearance"]),
                               canopy=float(d["canopy"]), profile=d["profile"])
        self.w.add(box([.489, .04]))
        self.p = Planner()
        self.p.slide_boxes_only = True
        self.addCleanup(self.p.close)
        self.p.arm.guard.stand_margin = .003
        self.move = carry(self.w.objects[0])
        self.seen = Observation([box([.153, -.102])], None, names=("left", "right"))

    def nudge(self):
        return after_release(self.p, self.w, self.seen, {}, HOME, .085, Mock())

    def test_nudge_after_credit_uses_measured_pose_once(self):
        self.w.predict(self.move)
        self.w.update(self.seen)
        self.assertTrue(self.w.packed)
        p = self.nudge()
        self.assertIsNotNone(p, self.p.reasons)
        self.assertEqual(p.slide_kind, "after_release")
        np.testing.assert_allclose(p.obj.xy, self.seen.gifts[0].xy)
        self.assertLessEqual(np.linalg.norm(p.obj.xy-p.expected), .0601)
        self.assertIsNone(self.nudge())
        self.w.predict(p)
        self.assertIsNone(self.w.pending_nudge)
        observed = p.expected + [.009, 0]
        self.w.update(Observation([box(observed)], None, names=self.seen.names))
        self.assertAlmostEqual(self.w.slide_result["after"], np.linalg.norm(observed-self.w.goal.xy))

    def test_unseen_slide_not_logged_as_success(self):
        self.w.predict(self.move)
        p = self.nudge()
        self.w.predict(p)
        self.w.update(Observation([], None, names=self.seen.names))
        self.assertIsNone(self.w.slide_result["gain"])

    def test_unknown_canopy_skips_blocked_motion(self):
        self.w.goal.profile = None
        self.w.predict(self.move)
        self.assertIsNone(self.nudge())
        self.assertTrue(self.w.packed)

    def test_partial_planter_does_not_inflate_count(self):
        partial = replace(box(self.w.goal.xy + [-.027, .017], (.081, .052), .013, -1.31),
                          kind="contour", views=2, confidence=.36)
        self.w.update(Observation([partial, self.move.obj], None, names=self.seen.names))
        self.assertEqual(len(self.w.bases), 0)

    def test_partial_lid_uses_rigid_pose_only_with_edge_confirmation(self):
        from nudge import reacquire
        base = box([-.203, -.062], (.178, .124), .048, .122)
        lid = box([-.238, -.076], (.132, .122), .037, .07, -1)
        measured = box([-.212, -.065], base.size, base.height, .073)
        obs = Observation([lid], None, names=("left", "right", "wrist"))
        with patch("nudge.lid_pose", return_value=measured) as fit:
            self.assertIs(reacquire(base, obs, {}, HOME), measured)
            fit.assert_called_once()
        self.assertIsNone(reacquire(base, obs, {}, HOME))
        lid.height = .085
        with patch("nudge.lid_pose") as fit:
            self.assertIsNone(reacquire(base, obs, {}, HOME))
            fit.assert_not_called()

    def test_wrist_clear_of_both_rails_while_pushing_normal_to_face(self):
        for xy, size, h, yaw in [([.067, .120], (.083, .083), .042, 1.027),
                                ([-.100, .131], (.092, .068), .026, -1.181)]:
            with self.subTest(xy=xy):
                obj = box(xy, size, h, yaw)
                self.w.objects = [obj]
                self.w.pending_nudge = obj
                self.seen.gifts = [obj]
                p = self.nudge()
                self.assertIsNotNone(p, self.p.reasons)
                self.assertNotEqual(p.swivel, 0)
                direction = p.expected - obj.xy
                normal = np.array([np.cos(yaw), np.sin(yaw)])
                self.assertAlmostEqual(abs(direction @ normal), np.linalg.norm(direction))
                self.assertGreater(np.linalg.norm(direction), .014)
                self.assertLessEqual(np.linalg.norm(direction), .0601)
                self.assertTrue(self.p.arm.check(HOME, .018, p.steps))

    def test_short_stroke_has_same_clearance_as_longer_push(self):
        from slide import track
        b = box([-.211667, -.065074], (.17764, .12447), .048, .07308)
        self.w.goal.xy = np.array([-.0195, -.03946])
        angle = b.yaw - np.pi
        line = track(b, self.w.goal, [], angle, .180, min_travel=.010)
        self.assertIsNotNone(line)
        self.assertTrue(.010 <= line[2] < .014)
        self.assertIsNone(track(b, self.w.goal, [], angle, .170, min_travel=.010))
        self.assertIsNone(track(b, self.w.goal, [], angle, .180))

    def test_no_blind_push(self):
        self.w.predict(self.move)
        self.seen.gifts = []
        self.assertIsNone(self.nudge())
        self.assertIsNone(self.w.pending_nudge)

    def test_no_push_on_a_stack_or_across_a_neighbour(self):
        for xy, z in (([.151, -.104], .024), ([.06, -.071], 0.)):
            self.w.objects = [self.move.obj, replace(box(xy, uid=1), support=z)]
            self.w.predict(self.move)
            self.assertIsNone(self.nudge())

    def test_no_push_for_ring_miss_or_upper_layer(self):
        self.w.predict(self.move, False)
        self.assertIsNone(self.w.pending_nudge)
        self.w.goal.mode = "ring"
        self.w.predict(self.move)
        self.assertIsNone(self.w.pending_nudge)
        self.w.goal.mode = "tree"
        self.move.drop.bottom = .038
        self.w.predict(self.move)
        self.assertIsNone(self.w.pending_nudge)

    def test_ordinary_grip_keeps_priority(self):
        self.assertIs(prefer_slide(self.p, self.w, HOME, .085, self.move,
                                   time.monotonic()+1), self.move)

    def test_large_box_direct_and_opt_out(self):
        big = box([-.4, -.138], (.179, .123), .046, -.171)
        self.w.objects = [big]
        original = carry(big)
        def select():
            return prefer_slide(self.p, self.w, HOME, .085, original, time.monotonic()+2)
        p = select()
        self.assertEqual(p.slide_kind, "direct", self.p.reasons)
        self.assertLess(np.linalg.norm(p.expected-self.w.goal.xy), .197)
        self.p.allow_slide = False
        self.assertIs(select(), original)
        self.p.allow_slide = True
        self.w.hidden.add(0)
        self.assertIs(select(), original)

    def test_tentative_overlap_requires_two_contradictions(self):
        a = box([-.40, -.138], (.179, .123), .046, -.171)
        b = replace(box([-.492, -.19], (.063, .040), .2, .04, -1), views=2, confidence=.30)
        self.w.objects = [a]
        def observe(*items):
            self.w.update(Observation(list(items), None, names=self.seen.names))
        observe(a,b)
        observe(a)
        self.assertEqual(len(self.w.objects), 2)
        observe(a)
        self.assertEqual(len(self.w.objects), 1)
        observe(a,b)
        observe(a,b)
        observe(a)
        observe(a)
        self.assertEqual(len(self.w.objects), 2)

    def test_station_finishes_last_box_before_packed(self):
        images = {"left": None, "right": None}
        rig = SimpleNamespace(rings=images, errors={})
        job = Mock()
        actor = Mock()
        actor.start.return_value = (HOME, {"POS": 128})
        actor.position.return_value = HOME
        actor.width.return_value = .085
        actor.prepare.return_value = (([dict(seconds=18.)], 0, None), "")
        actor.execute.return_value = (True, HOME, {"POS": 128})
        self.p.choose = Mock(return_value=self.move)
        w = self.w
        seen = Observation([self.move.obj], None, names=tuple(images))
        with patch("station.still", side_effect=[seen, self.seen, self.seen, self.seen]):
            session(SimpleNamespace(moves=0, seconds=420),job,
                    SimpleNamespace(world=w, planner=self.p, vision=None),actor,rig,
                    clock=lambda: 0., exposure=lambda *_: (images, {}))
        self.assertTrue(self.p.allow_slide)
        self.assertFalse(self.p.allow_relay)
        self.assertEqual(actor.execute.call_count, 2)
        self.assertEqual(actor.execute.call_args.args[0].slide_kind, "after_release")
        self.p.choose.assert_called_once()
        self.assertIn("slide_result", [c.args[0] for c in job.log.call_args_list])


if __name__ == "__main__":
    unittest.main(verbosity=2)

