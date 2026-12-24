"""Offline regression against FK, contact geometry and a saved RGB reconstruction."""

from pathlib import Path
import json
import sys
import time
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm import HOME, INV, fast, pose, clouds, center
from collision import payload_reason, swept_tree, neighbours
from perception import Goal, Gift
from plan import Planner
from sidegrip import alternate, envelope, heights
from world import World


def scene():
    doc = json.loads(Path(__file__).with_name("side_scene.json").read_text())

    def parse(cls, data):
        return cls(
            **{k: np.array(v) if k in ("xy", "poly", "size", "profile") else v for k, v in data.items()}
        )

    w = World()
    w.goal = parse(Goal, doc["goal"])
    for o in doc["objects"]:
        w.add(parse(Gift, o))
    return w, np.array(doc["q"]), doc["w"]


class SideGrip(unittest.TestCase):
    def test_tool_envelope_includes_open_and_missed_grip(self):
        # Transform each physical component directly into a tilted grasp.
        # Compare with the cached range, including the free travel on a miss.
        tcp = INV @ fast(HOME)[0]
        for mm in (48, 97, 123):
            gaps = np.array([mm, mm - 19, mm + 16]) * 0.001
            for roll in (-1, 1):
                for degrees in (42, 60, 73, 85):
                    a = 0.47
                    m = (
                        INV
                        @ pose([0.15, 0.07], 0, a + roll * np.pi / 2, gaps[0], -np.deg2rad(degrees), a)
                        @ np.linalg.inv(tcp)
                    )
                    z = []
                    for name, p in clouds(np.tile(HOME, (3, 1)), gaps):
                        if name not in ("wrist_1_link", "wrist_2_link", "forearm_link", "upper_arm_link"):
                            z.append(np.einsum("...i,i->...", p, m[2, :3]).min() + m[2, 3])
                    pts, h = envelope(mm, mm + 16, roll, degrees)
                    self.assertTrue(np.isfinite(pts).all())
                    self.assertAlmostEqual(h, -min(z), places=8)

    def test_center_and_raised_contact(self):
        def options(h, roll):
            _, floor = envelope(97, 113, roll, 80)
            return list(heights(h, floor + 0.004, 0.05, np.deg2rad(80)))

        self.assertFalse(options(0.043, 1))
        self.assertGreater(options(0.043, -1)[0], 0.043 / 2)
        self.assertAlmostEqual(options(0.074, -1)[0], 0.037)
        self.assertFalse(list(heights(0.005, 0.042, 0.04, np.deg2rad(48))))

    def test_level_carry(self):
        world, q, width = scene()
        planner = Planner()
        self.addCleanup(planner.close)
        planner.arm.guard.stand_margin = 0.003
        plan = alternate(planner, world, q, width, time.monotonic() + 12.0)
        self.assertIsNotNone(plan)
        others = [o for o in world.objects if o is not plan.obj]
        self.assertTrue(planner.arm.check(q, width, plan.steps))
        self.assertFalse(swept_tree(q, width, plan.steps, world.goal))
        self.assertFalse(neighbours(q, width, plan.steps, others))
        self.assertFalse(payload_reason(plan.obj, plan.steps, world.goal, others))
        pick = next(s for s in plan.steps if s.phase == "pick")
        place = next(s for s in plan.steps if s.phase == "place")
        pos = center(pick.q, plan.grip.width)
        np.testing.assert_allclose(pos[:2], plan.obj.xy + plan.grip.offset, atol=0.00002)
        self.assertAlmostEqual(pos[2], plan.obj.support + plan.grip.height, places=4)
        # The relative transform may yaw but leaves the gift upright.
        src = INV @ fast(pick.q)[0]
        dst = INV @ fast(place.q)[0]
        delta = dst @ np.linalg.inv(src)
        np.testing.assert_allclose(delta[:3, 2], [0, 0, 1], atol=0.0001)
        end = delta @ np.r_[plan.obj.xy, plan.obj.support, 1.0]
        np.testing.assert_allclose(end[:2], plan.drop.xy, atol=0.0001)
        self.assertTrue(0.003 < end[2] - plan.drop.bottom < 0.007)
        self.assertAlmostEqual(
            plan.summary()["side_pitch_deg"], np.degrees(np.arccos(-src[2, 2])), places=2
        )


if __name__ == "__main__":
    unittest.main()
