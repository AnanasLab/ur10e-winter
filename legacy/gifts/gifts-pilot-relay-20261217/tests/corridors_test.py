"""Tests for observation, a swept open hand and search under a common deadline."""

import sys, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm import HOME
from branch_map import Hull, refresh
from collision import hit_tree, neighbours
from corridors import via_points
from geometry import rect
from insert import approach
from packing import source_grips
from perception import Goal, Gift
from pilot import Pilot
from plan import Planner


class Orthographic:
    eye = np.array([0.0, 0.0, 1.0])
    C = np.diag([1.0, 1.0, -1.0, 1.0])
    wh = np.array([256, 256])

    def __init__(self, axis):
        self.axis = axis

    def pixels(self, xyz):
        return 128 + 400 * xyz[:, [self.axis, 1 - self.axis]]


def synthetic_goal():
    return Goal("tree", np.zeros(2), canopy=0.20, clearance=0.17, profile=np.full((75, 48), 0.2))


class Routes(unittest.TestCase):
    def test_only_confirmed_gap_opens(self):
        tree = synthetic_goal()
        mask = np.ones((256, 256), np.uint8)
        # A gap between two branches in both silhouettes.
        left = mask.copy()
        left[99:157, 164:217] = 0
        models = [("left", Orthographic(0), left), ("right", Orthographic(1), left.T.copy())]
        p = np.array([[0.150, 0.0, 0.230]])
        self.assertTrue(hit_tree(p, tree))
        tree.hull = Hull(tree, models[:1])
        self.assertTrue(hit_tree(p, tree))
        tree.hull = Hull(tree, models)
        self.assertFalse(hit_tree(p, tree))
        self.assertTrue(hit_tree(np.array([[0.090, 0.0, 0.230]]), tree))
        self.assertTrue(hit_tree(np.array([[0.060, 0.0, 0.230]]), tree))
        self.assertTrue(hit_tree(np.array([[0.090, 0.0, 0.230], [0.150, 0.0, 0.230]]), tree))

    def test_changed_baseline_and_reset(self):
        goal = synthetic_goal()
        for dx in [0.0, 0.02, 0.2]:
            v = synthetic_goal()
            cam = SimpleNamespace(eye=np.array([dx, 0.1, 0.7]))
            v.silhouettes = {"wrist": ("wrist", cam, None)}
            refresh(goal, v)
        self.assertEqual(len(goal.wrists), 2)
        goal.hull = object()
        v.xy[0] = 0.035
        refresh(goal, v)
        self.assertFalse(goal.wrists)
        self.assertIsNone(goal.hull)

    def test_arc_is_not_a_repeated_straight_line(self):
        goal = synthetic_goal()
        a, b = np.array([-0.38, 0.0]), np.array([0.38, 0.0])
        self.assertEqual(via_points(a, b, goal, 1), [])
        via = via_points(a, b, goal, 2)
        self.assertEqual(len(via), 2)
        self.assertGreater(min(p[1] for p in via), goal.canopy + 0.08)
        self.assertLess(via[0][0], 0)
        self.assertGreater(via[1][0], 0)

    def test_disputed_approach(self):
        # Recorded RGB fit for a diagonal ingress across one box corner.
        xy = np.array([-0.10186, 0.14252])
        size = np.array([0.08251, 0.06986])
        yaw = 1.37968
        obj = Gift(xy, rect(xy, size, yaw), 0.06870, yaw, size, "box")
        goal = Goal(
            "tree", np.array([0.1295, 0.004]), canopy=0.25, clearance=0.17, profile=np.full((75, 48), 0.076)
        )
        g = min(source_grips(obj, []), key=lambda g: abs(g.yaw - yaw))
        p = Planner()
        self.addCleanup(p.close)
        entry, why = approach(p.arm, HOME, 0.026, obj, g, goal, [], 0.55, -1, 0, False, high=0.106, route=1)
        self.assertIsNotNone(entry, why)
        seq = entry.motion.seq
        fetch = seq[: next(i for i, x in enumerate(seq) if x.phase == "grip")]
        self.assertFalse(neighbours(HOME, g.open, fetch, [obj]))

    def test_fourth_search_and_deadline(self):
        pilot = Pilot(threaded=False, limit=420)
        self.addCleanup(pilot.close)
        pilot.world.goal = synthetic_goal()
        obs = dict(images={"left": 1, "right": 1}, time=0.0, q=HOME, gripper_width=0.026)
        with (
            patch.object(pilot, "think", return_value=("no_path", None)),
            patch("pilot.viewpoint", return_value=None),
        ):
            for t in (0.0, 10.0, 20.0, 30.0, 40.0):
                pilot.tick(dict(obs, time=t))
            self.assertFalse(pilot.done)
            self.assertEqual(pilot.retries, 5)
            self.assertTrue(pilot.tick(dict(obs, time=419.0))["finish"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
