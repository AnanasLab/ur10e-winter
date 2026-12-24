"""Public contract, delayed dispatch, trajectory rejection and worker failure tests."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from sorbonne import Q0
from sorbonne_control import Env
from sorbonne_control.control import (
    Controller,
    target,
    DT,
    MAX,
    MIN,
    ACC,
    SPEED,
    poses,
    jac,
    decelerate,
)
from sorbonne_control.runner import episode, replay


class Contracts(unittest.TestCase):
    def env(self):
        env = Env(engine="mujoco", quality="off")
        self.addCleanup(env.close)
        env.reset()
        return env

    def test_action_and_snapshot(self):
        env = self.env()
        for args in [
            (Q0, np.inf),
            (Q0, -0.01),
            (Q0, 0.141),
            (Q0[:5], 0.1),
            (Q0 * np.nan, 0.05),
            (Q0, True),
        ]:
            with self.assertRaises(ValueError):
                env.step(*args)
        snap = env.observe()
        snap["q"][:] = 9
        self.assertTrue(np.allclose(env.observe()["q"], Q0))
        self.assertEqual(env.tick, 0)
        for width in np.linspace(0, 0.14, 101):
            from sorbonne.model import gap

            self.assertLess(abs(gap(poses(target(Q0, width))) - width), 1e-6)

    def test_retarget(self):
        env = self.env()
        vector = np.array([0.18, 0, 0, 0, 0, 0])
        env.step(Q0 + vector, 0.025)
        before = env.observe()
        self.assertGreater(before["dq"][0], 0)
        after = env.step(Q0 - vector, 0.01, elapsed=0.18)
        self.assertGreaterEqual(after["time"] - before["time"], 0.18)
        self.assertGreater(after["q"][0], before["q"][0])
        env.stop()
        self.assertFalse(np.any(env.controller.v))

    def test_timeout_tick(self):
        env = self.env()
        env.step(Q0 + 0.2, 0.06)
        v = env.controller.v.copy()
        env.advance(deadline=0)
        self.assertEqual(env.controller.why, "deadline")
        np.testing.assert_allclose(env.controller.v, decelerate(v))

    def test_trajectory(self):
        env = self.env()
        bad = [(0.5, Q0, 0.01), (0.55, Q0 + 0.3, 0.1)]
        with self.assertRaises(ValueError):
            env.follow_trajectory(bad)
        self.assertFalse(env.path)
        self.assertEqual(env.tick, 0)
        env.follow_trajectory([(0.6, Q0 + 0.015, 0.008), (1.2, Q0, 0.001)])
        env.advance(50)
        self.assertGreater(max(abs(env.controller.v)), 0.001)
        env.stop()
        self.assertFalse(env.path)
        env.reset()
        env.follow_trajectory([(0.6, Q0 + 0.015, 0.008), (1.2, Q0, 0.001)])
        env.advance(151)
        np.testing.assert_allclose(env.controller.x, target(Q0, 0.001), atol=1e-10)

    def test_limits(self):
        rng = np.random.default_rng(42)
        c = Controller()
        self.addCleanup(c.close)
        for i in range(1200):
            if i % 45 == 0:
                goal = np.clip(c.x + rng.normal(0, 0.35, 7), MIN, MAX)
            v = c.v.copy()
            c.step(goal)
            self.assertTrue(np.all(abs(c.v) <= SPEED + 1e-8))
            self.assertTrue(np.all(abs(v - c.v) <= ACC * DT + 1e-8))
            self.assertLessEqual(np.linalg.norm(jac(c.frames)[:3] @ c.v[:6]), 0.400001)

    def test_worker(self):
        env = self.env()
        policies = {
            "timeout": "import time\ndef policy(o):\n if o['time']>.1:time.sleep(2)\n return o['q']+.1,.12",
            "policy_error": "def policy(o):return o['q']*float('nan'),0",
            "startup_error": "raise RuntimeError('test')",
            "time_limit": "def policy(o):return o['q'],0",
        }
        with tempfile.TemporaryDirectory() as d:
            for status, body in policies.items():
                with self.subTest(status=status):
                    file = Path(d) / f"{status}.py"
                    file.write_text(body)
                    out = Path(d) / status
                    result = episode(env, file, out, timeout=0.12, limit=0.4)
                    self.assertTrue(result["status"].startswith(status), result)
                    self.assertFalse(np.any(env.controller.v))
                    if status == "timeout":
                        self.assertGreater(np.max(abs(env.controller.x[:6] - Q0)), 0)
                        last = json.loads(
                            (out / "decisions.jsonl").read_text().splitlines()[-1]
                        )
                        self.assertNotIn("accepted", last)

    def test_physical_transfer(self):
        env = self.env()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "episode"
            result = episode(env, "examples/transfer.py", out)
            self.assertTrue(result["success"], result)
            self.assertEqual(result["unwanted_contacts"], 0)
            self.assertGreater(result["diagnostics"]["lift_m"], 0.09)
            self.assertLess(replay(env, out), 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
