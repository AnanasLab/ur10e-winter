"""Small adversarial scoring examples, independent of the motion of a policy."""

import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from sorbonne_control.layout import INV, pose, target_center, generate
from sorbonne_control.gifts import Gifts
from fixture import fixture


class Rules(unittest.TestCase):
    def scene(self, mode):
        t = Gifts(mode, demo=True)
        poses = fixture(mode, t.specs) + [t.specs[-1]["pose"]]
        truth = {
            "objects": {
                s["name"]: dict(pose=p, velocity=np.zeros(6))
                for s, p in zip(t.specs, poses)
            },
            "contacts": [dict(a=k, b="working_surface", normal_N=1.0) for k in t.names],
        }
        t.links = {"left_inner_finger_pad"}
        t.remaining = 250
        return t, truth

    def test_ring_edge(self):
        t, x = self.scene("ring")
        x["objects"]["gift1"]["pose"] = pose(
            *(target_center("ring", 0) + [0.17, 0]), 0.025
        )
        t.substep(x)
        self.assertEqual(t.reasons["gift1"], {"outside"})

    def test_tree_overhang(self):
        t, x = self.scene("tree")
        x["objects"]["gift1"]["pose"] = pose(
            *(target_center("tree", 0) + [0.199, 0]), 0.025
        )
        t.substep(x)
        self.assertFalse(t.reasons["gift1"])

    def test_latched_fall(self):
        t, x = self.scene("tree")
        p = x["objects"]["tree"]["pose"]
        p[:3, :3] = Rotation.from_euler("x", 35, degrees=True).as_matrix()
        t.substep(x)
        p[:3, :3] = np.eye(3)
        t.substep(x)
        self.assertTrue(t.terminal)
        self.assertEqual(t.fall_at, 1)

    def test_moving_and_touched(self):
        t, x = self.scene("ring")
        x["objects"]["gift2"]["velocity"][2] = 0.1
        x["contacts"].append(dict(a="gift1", b="left_inner_finger_pad", normal_N=1.0))
        t.substep(x)
        x["objects"]["gift2"]["velocity"][2] = 0
        x["contacts"].pop()
        for _ in range(249):
            t.substep(x)
        self.assertEqual(t.reasons["gift2"], {"moving"})
        self.assertEqual(t.reasons["gift1"], {"robot_contact"})

    def test_density_only(self):
        for mode in ("ring", "tree"):
            for a, b in zip(
                generate(mode, 9, (110, 110)), generate(mode, 9, (220, 220))
            ):
                np.testing.assert_array_equal(a["pose"], b["pose"])
                if "density" in a:
                    self.assertAlmostEqual(b["mass"], 2 * a["mass"])

    def test_ribbon_variants(self):
        from sorbonne.paper import wrap_texture
        from sorbonne.paths import ROOT
        from PIL import Image

        choices = {}
        for seed in range(40):
            a = generate("tree", seed)
            b = generate("ring", seed)
            for item, other in zip(a[:-1], b[:-1]):
                self.assertEqual(item["ribbon"], other["ribbon"])
                self.assertEqual(item["pattern"], other["pattern"])
                choices.setdefault(item["form"], set()).add(item["ribbon"] is None)
                self.assertTrue((ROOT / "paper" / wrap_texture(item)).is_file())
        self.assertEqual(
            choices,
            {
                k: {True, False}
                for k in (
                    "box",
                    "round",
                    "heart",
                    "hex",
                    "fir",
                    "oval",
                    "star",
                    "window",
                    "fold",
                )
            },
        )
        for i in range(8):

            def texture(style):
                p = ROOT / "paper" / wrap_texture(dict(pattern=i, ribbon=style))
                with Image.open(p) as im:
                    return np.array(im)

            plain = texture(None)
            for j in range(5):
                diff = np.any(plain != texture(j), axis=2)
                self.assertTrue(diff[256].any() and diff[:, 256].any())
                diff[225:288, :] = False
                diff[:, 225:288] = False
                self.assertFalse(diff.any())

    def test_seven_by_seed(self):
        from sorbonne_control.layout import CATALOG

        seen = set()
        for seed in range(40):
            t = Gifts(seed=seed)
            self.assertEqual(t.mode, "tree" if seed % 2 else "ring")
            self.assertEqual(t.specs[-1]["form"], t.mode)
            self.assertEqual(len(t.names), 7)
            self.assertEqual(len(set(t.catalog)), 7)
            seen.update(t.catalog)
            for s, q in zip(t.props(), generate(seed=seed)):
                np.testing.assert_array_equal(s["pose"], q["pose"])
                self.assertEqual(s["size"], q["size"])
                self.assertEqual(s["mass"], q["mass"])
        self.assertEqual(seen, set(CATALOG))
        for bad in [-1, True, 1.5]:
            with self.assertRaises(ValueError):
                Gifts(seed=bad)

    def test_gift_dimensions(self):
        for n in (5, 6, 7):
            for seed in range(24):
                props = generate("ring", seed, count=n)[:-1]
                self.assertEqual(len(props), n)
                for item in props:
                    a, b, h = item["size"]
                    self.assertLessEqual(min(a, b), 0.12)
                    self.assertLessEqual(max(a, b), 0.19)
                    self.assertLess(h, 0.12)
                    if item["form"] in ("round", "heart"):
                        self.assertGreaterEqual(a, 0.10)
                        self.assertLessEqual(b, a)
                    if item["form"] == "round":
                        self.assertEqual(a, b)

    def test_close_start_permitted(self):
        nearest = []
        for k in range(24):
            s = generate("ring", k)
            for item in s[:-1]:
                from sorbonne_control.layout import polygons, FLOOR

                p = INV @ item["pose"]
                xyz = (*p[:2, 3], np.arctan2(p[1, 0], p[0, 0]))
                for q in polygons(item, xyz):
                    nearest.append(min(np.min(q - FLOOR[:2]), np.min(FLOOR[2:] - q)))
        self.assertLess(min(nearest), 0.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)
