"""Tests for the once-per-session survey. No camera or robot connection."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from arm import HOME, Arm
from crown import Survey, overhead
from geometry import rect, rig
from perception import Goal, Gift, Observation
from world import World


class Crown(unittest.TestCase):
    def setUp(self):
        self.world = World()
        self.world.goal = Goal(
            "tree", np.array([0.032, -0.082]), profile=np.zeros((75, 48))
        )
        self.arm = Arm(0.003)
        self.addCleanup(self.arm.close)
        self.planner = SimpleNamespace(arm=self.arm)
        self.goal = self.world.goal
        self.goal.silhouettes = {
            "wrist": ("wrist", rig(HOME)["wrist"], np.ones((720, 1280), "uint8"))
        }
        self.survey = Survey()
        self.log = Mock()

    def start(self, names=("wrist", "left", "right")):
        return self.survey.start(
            self.planner,
            self.world,
            HOME,
            0.14,
            Observation([], self.goal, names=names),
            self.log,
        )

    def test_move_the_camera_not_tcp(self):
        step = self.start()
        self.assertIsNotNone(step)
        cam = rig(step.q)["wrist"]
        self.assertLess(np.linalg.norm(cam.eye[:2] - self.goal.xy), 0.001)
        self.assertLess(cam.C[2, 2], -0.999)
        self.assertAlmostEqual(step.width, 0.14)
        self.assertIsNone(self.start())

    def test_missing_camera_keeps_initial_axis(self):
        self.assertIsNone(self.start(("left", "right")))
        np.testing.assert_array_equal(self.goal.xy, [0.032, -0.082])

    def test_disappearing_mask_does_not_repeat_survey(self):
        step = self.start()
        self.survey.finish(self.world, Observation([], None), self.log)
        self.assertIsNone(self.start())
        back = self.survey.depart(self.arm, self.world, step.q, 0.14)
        np.testing.assert_array_equal(back.q, HOME)

    def test_ring_and_later_moves(self):
        self.world.moves = 1
        self.assertIsNone(self.start())
        self.world.moves = 0
        self.world.goal = Goal("ring", self.goal.xy)
        self.assertIsNone(self.start())

    def test_planter_is_not_a_package(self):
        def box(x):
            p = self.goal.xy + np.array([x, 0.0])
            size = np.array([0.065, 0.06])
            return Gift(p, rect(p, size, 0.0), 0.048, 0.0, size, "box")

        self.world.update(
            Observation([box(0), box(0.15)], self.goal, names=("left", "right"))
        )
        self.assertEqual(len(self.world.bases), 1)
        self.assertAlmostEqual(self.world.bases[0].xy[0], 0.182)

    def test_unreachable_pose_continues(self):
        arm = Mock()
        arm.check.return_value = False
        arm.reason = "panel"
        self.assertIsNone(overhead(arm, self.world, HOME, 0.08))


if __name__ == "__main__":
    unittest.main(verbosity=2)
