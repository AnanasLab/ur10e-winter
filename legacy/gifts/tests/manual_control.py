"""Same-reference tests with no device, socket, or camera."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
from jog.executor import Link, HEADER, IN
from jog.motion import Planner, feedback, poses, REF, RESERVE, SELF, REACTION
from sorbonne_control.control import Controller, Guard, decelerate, jac, DT
from sorbonne.model import Q0


class Jog(unittest.TestCase):
    def setUp(self):
        self.p = Planner()
        self.addCleanup(self.p.close)
        self.x = feedback(Q0, 2)
        self.p.reset(self.x)

    def test_shared(self):
        c = Controller(
            guard=Guard(tcp_limit=REF, stand_margin=RESERVE, self_margin=SELF),
            reaction_s=REACTION,
        )
        self.addCleanup(c.close)
        c.reset(self.x)
        observations = 0
        for keys, count in [
            (["f"], 70),
            (["r"], 50),
            ([], 14),
            (["1"], 22),
            (["shift", "1"], 40),
            ([], 15),
            (["left"], 40),
            (["q"], 10),
            ([], 15),
        ]:
            for _ in range(count):
                q = self.p.drive(c.x, c.v[:6], keys)
                c.keys(set(keys))
                np.testing.assert_array_equal(q, c.x[:6])
                self.assertEqual(c.x[6], self.x[6])
                self.assertLessEqual(
                    np.linalg.norm(jac(c.frames)[:3] @ c.v[:6]), REF + 1e-8
                )
                observations += 1
        self.assertFalse(np.any(c.v))
        self.assertEqual(observations, 276)

    def test_release_reversal_and_missed_budget(self):
        c = self.p.controller
        for _ in range(30):
            self.p.drive(c.x, c.v[:6], ["2"])
        self.assertGreater(c.v[1], 0)
        v = c.v.copy()
        self.p.drive(c.x, c.v[:6], ["2"], deadline=0.0)
        np.testing.assert_allclose(c.v, decelerate(v))
        self.assertEqual(c.why, "deadline")
        self.p.drive(c.x, c.v[:6], ["shift", "2"])
        self.assertGreater(c.v[1], 0)
        for _ in range(18):
            self.p.drive(c.x, c.v[:6], ["shift", "2"])
        self.assertLess(c.v[1], 0)
        v = c.v.copy()
        self.p.drive(c.x, c.v[:6], [])
        np.testing.assert_allclose(c.v, decelerate(v))

    def test_stop_and_retreat(self):
        c = self.p.controller
        blocked = 0
        for _ in range(1200):
            self.p.drive(c.x, c.v[:6], ["f"])
            blocked += int(c.blocked)
        reading = self.p.measure(c.x)
        self.assertGreater(blocked, 0)
        self.assertGreater(reading["stand"]["mm"], 1000 * RESERVE)
        self.assertLess(reading["stand"]["mm"], 1000 * RESERVE + 2)
        for _ in range(80):
            self.p.drive(c.x, c.v[:6], ["r"])
        self.assertGreater(
            self.p.measure(c.x)["stand"]["mm"], reading["stand"]["mm"] + 20
        )
        self.assertFalse(c.blocked)

    def test_deadline_through_transport(self):
        # Advance a fake clock at the last geometric check or after packing.
        # Decode exactly what would have been sent, with no live connection.
        p = self.p
        c = p.controller
        for stage in ("on_time", "geometry", "packet"):
            with self.subTest(stage=stage):
                p.reset(self.x)
                for _ in range(2):
                    p.drive(c.x, c.v[:6], ["1"])
                x, v = c.x.copy(), c.v.copy()
                link = Link.__new__(Link)
                link.recipe, link.seq, link.socket = 1, 77, Mock()
                link.last_goal = x[:6]
                expected = v * 1.5 if stage == "on_time" else decelerate(v)
                with (
                    patch(
                        "jog.motion.time.monotonic",
                        side_effect=[0, DT if stage == "geometry" else 0],
                    ),
                    patch(
                        "jog.executor.now", return_value=DT if stage == "packet" else 0
                    ),
                ):
                    q = p.drive(x, v[:6], ["1"], deadline=DT, publish=link.publish)
                link.socket.sendall.assert_called_once()
                data = link.socket.sendall.call_args.args[0]
                packet = IN.unpack(data[HEADER.size :])
                self.assertEqual(packet[:3], (1, 77, 0))
                np.testing.assert_array_equal(packet[3:], q)
                np.testing.assert_array_equal(q, link.last_goal)
                np.testing.assert_allclose(
                    q, (x + expected * DT)[:6], rtol=0, atol=1e-12
                )
                np.testing.assert_allclose(c.v, expected, rtol=0, atol=1e-12)
                self.assertEqual(c.why, "" if stage == "on_time" else "deadline")
                np.testing.assert_array_equal(c.x[:6], q)

    def test_nearest(self):
        for pos in (2, 130, 245):
            x = feedback(Q0, pos)
            d = self.p.measure(x)
            expected = self.p.g.s.query(poses(x), 0.55)[0]
            self.assertAlmostEqual(
                d["stand"]["mm"], 1000 * expected["separation"], places=5
            )
            self.assertEqual(d["stand"]["part"], expected["part"])
            for p in ("own", "stand", "tool"):
                a, b = np.reshape(d[p]["points"], (2, 3))
                self.assertAlmostEqual(np.linalg.norm(a - b), d[p]["mm"], places=4)


if __name__ == "__main__":
    unittest.main()
