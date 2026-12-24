"""Regression tests for the isolated Winter ZIP transport. No hardware or Isaac."""

import tempfile
import unittest
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backends.real import Observer
from service.projects import project_bytes, validate
from service.worker import Project
from sorbonne_control.control import HOME
from sorbonne_control.environment import Env


class Transport(unittest.TestCase):
    def test_metric_depth_preserves_isaac_precision(self):
        from sorbonne.depth import DepthSensor

        source = np.array([[np.nan, 0, np.inf, .02, .123456, 8.]], dtype=np.float32)
        source.flags.writeable = False
        for model, value in (("isaac", .123456), ("stereo", .123)):
            result = DepthSensor(5).apply(source, "left", model)
            expected = np.array([[0, 0, 0, 0, value, 0]], dtype=np.float32)
            np.testing.assert_array_equal(result, expected)
            self.assertFalse(np.shares_memory(result, source))

    def test_parallel_isaac_depth_matches_serial_frames(self):
        from concurrent.futures import ThreadPoolExecutor
        from sorbonne.depth import DepthSensor

        batch = DepthSensor(5)
        serial = DepthSensor(5)
        source = np.random.default_rng(42).uniform(.05, 2, (36, 64)).astype(np.float32)
        source[1:4] = 0
        source[10:12] = np.nan
        source.flags.writeable = False
        cameras = dict(left=source, right=source[:, ::-1],
                       wrist=source[:, :, None], shoulder_down=source[::2])
        with ThreadPoolExecutor(4) as pool:
            for _ in range(3):
                result = batch.isaac_batch(cameras, pool)
                for k, frame in cameras.items():
                    expected = serial.apply(frame, k, model="isaac")
                    np.testing.assert_array_equal(result[k], expected)
                    self.assertTrue(np.isfinite(result[k]).all())
                    self.assertTrue((result[k][~np.isfinite(frame.squeeze())] == 0).all())
        self.assertEqual(serial.frame, batch.frame)

    def test_final_exposure_once(self):
        env = Env.__new__(Env)
        env.future = Future()
        env.tick, env.lag, env.pending = 10, 0, deque()
        env.exposure = (8, HOME[:6].copy())
        captured = dict(rgb={"left": "last frame"}, depth={"left": "last depth"})
        env.future.set_result(captured)
        calls = []
        env.on_frame = lambda stamp, q, frames: calls.append((stamp, frames))
        env._flush_frame()
        env._flush_frame()
        self.assertEqual(calls, [(8, captured["rgb"])])
        self.assertIs(env.latest[2], captured)
        self.assertIsNone(env.future)

    def test_zip_actions_and_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "agent.py").write_text("""import sdk
def policy(o):
    assert sdk.specification()['clock']['observation_hz'] == 5
    assert o['depth']['left'].dtype.name == 'float32'
    assert o['depth']['left'][0, 0] == 1.25
    assert not o['depth']['left'].flags.writeable
    assert o['images']['left'][0, 0, 2] == 7
    if o['tick'] == 1:
        return sdk.action(o['q'], .04)
    if o['tick'] == 2:
        return o['q'], .05
    return {'finish': True}
""")
            blob = project_bytes(
                src, "tree", "Test", "agent.py:policy", "policy", ["left"]
            )
            root = Path(tmp) / "project"
            validate(blob, root)
            rgb = np.full((2, 3, 3), 7, np.uint8)
            obs = dict(
                q=HOME[:6],
                frames={},
                images={"left": rgb},
                depth={"left": np.full((2, 3), 1.25, np.float32)},
            )
            with Project(root) as project:
                for tick, width in [(1, 0.04), (2, 0.05)]:
                    result = project.infer(dict(obs, tick=tick))
                    np.testing.assert_allclose(result["q_target"], HOME[:6])
                    self.assertEqual(result["gripper_width"], width)
                self.assertEqual(project.infer(dict(obs, tick=3)), {"finish": True})

    def test_agent_recording_is_opt_in(self):
        from types import SimpleNamespace
        from service.dispatch import dispatch

        with tempfile.TemporaryDirectory() as tmp, patch("evaluators.Simulation") as simulation, \
                patch("evaluators.Project"):
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "agent.py").write_text("def policy(obs): return {'finish': True}\n")
            project = root / "test.zip"
            project.write_bytes(project_bytes(
                src, "tree", "Test", "agent.py:policy", "policy", ["left"]
            ))
            env = simulation.return_value.__enter__.return_value
            env.reset.return_value = ({}, {})
            env.done = True
            env.close.return_value = dict(status="finished", seed=6, score=0)
            for record in (False, True):
                out = root / str(record)
                args = SimpleNamespace(backend="isaac", project=project, out=out,
                                       seed=6, limit=3, recording=None, capture_output=True)
                if record:
                    args.record_session = True
                dispatch(args)
                expected = out / "0/session" if record else None
                self.assertEqual(simulation.call_args.kwargs["recording"], expected)
                self.assertTrue((out / "summary.json").is_file())
                self.assertTrue((out / "0/result.json").is_file())
                self.assertTrue((out / "project/agent.py").is_file())

    def test_exposure_pose_uses_rtde_clock(self):
        from backends.real import exposure_pose

        # A burst of delayed reads, still sampled at 500 Hz by the robot.
        rows = []
        for i in range(60):
            t = i * .002
            received = 10 + (max(t, .076) if .042 <= t < .076 else t)
            rows.append(dict(t=received, controller_s=t, normal=True,
                             q=np.full(6, t), v=np.ones(6)))
        np.testing.assert_allclose(exposure_pose(rows, 10.051), np.full(6, .051))
        self.assertIsNone(exposure_pose(rows[:21] + rows[38:], 10.051))
        self.assertIsNone(exposure_pose(rows, 9.999))
        self.assertIsNone(exposure_pose(rows, 10.125))
        rows[25]["normal"] = False
        self.assertIsNone(exposure_pose(rows, 10.051))

    def test_recording_telemetry(self):
        # No device connections. Feed simulated RTDE samples through telemetry().
        from contextlib import contextmanager

        source = Observer(recording=Path("unused.sqlite"))
        self.addCleanup(source.close)
        samples = iter([1.0, 1.002, 1.004])

        class Reader:
            def read(self):
                t = next(samples)
                if t == 1.004:
                    source.stopped = True
                return dict(received_s=t, controller_s=t-1, normal=True)

        @contextmanager
        def synthetic():
            yield Reader()

        with patch("backends.real.rtde", synthetic):
            source.telemetry()
        self.assertFalse(source.errors)
        self.assertEqual([x["t"] for x in source.rows["state"]], [1.0, 1.002, 1.004])

    def test_observer_reconnect_resets_exposure_clock(self):
        from contextlib import contextmanager
        from backends.real import exposure_pose

        src = Observer()
        self.addCleanup(src.close)
        src.errors["wrist"] = "independent camera error"
        def packet(t, controller, q):
            return dict(received_s=t, controller_s=controller, normal=True,
                        q=np.full(6, float(q)), v=np.zeros(6))
        sessions = iter([
            ConnectionRefusedError("offline"),
            [packet(10., 50., 1), EOFError("unplugged")],
            [packet(10.03, 1., 2), packet(10.032, 1., 3)],
            [packet(10.06, .1, 4), packet(10.062, .102, 4)],
        ])
        @contextmanager
        def connect():
            rows = next(sessions)
            if isinstance(rows, Exception):
                raise rows
            class Reader:
                def read(reader):
                    if len(rows) == 2:
                        self.assertIn("state", src.errors)
                        self.assertFalse(src._state_samples)
                    else:
                        self.assertNotIn("state", src.errors)
                    row = rows.pop(0)
                    if isinstance(row, Exception):
                        raise row
                    if row["received_s"] == 10.062:
                        src.stopped = True
                    return row
            yield Reader()
        with patch("backends.real.rtde", connect), patch.object(src.condition, "wait_for", side_effect=[False]*3) as wait:
            src.telemetry()
        self.assertEqual(wait.call_count, 3)
        self.assertEqual(src.telemetry_epoch, 3)
        self.assertEqual(src.errors, {"wrist": "independent camera error"})
        self.assertEqual([s["t"] for s in src.rows["state"]], [10., 10.03, 10.06])
        self.assertIsNone(exposure_pose(src._state_samples, 10.05))
        np.testing.assert_allclose(exposure_pose(src._state_samples, 10.061), np.full(6, 4.))

    def test_close_cancels_reconnect(self):
        from threading import Event, Thread
        src = Observer()
        waiting = Event()
        wait = src.condition.wait_for
        def retry(predicate, timeout):
            waiting.set()
            return wait(predicate, timeout)
        with patch("backends.real.rtde", side_effect=TimeoutError()) as connect, \
                patch.object(src.condition, "wait_for", retry):
            src.thread = Thread(target=src.telemetry, daemon=True)
            src.thread.start()
            try:
                self.assertTrue(waiting.wait(2))
            finally:
                src.close()
            self.assertFalse(src.thread.is_alive())
            connect.assert_called_once()

    def test_rgbd_alignment(self):
        src = Observer()
        self.addCleanup(src.close)
        src.calibration["left"]["size"] = [3, 2]
        depth = np.arange(6, dtype=np.float32).reshape(2, 3)
        rgb = np.repeat(depth[:, :, None].astype(np.uint8), 3, axis=2)
        src.image(1, "left", src.clock(), rgb, depth)
        frame = src.latest()["left"]
        np.testing.assert_array_equal(frame["depth"], depth[::-1, ::-1])
        np.testing.assert_array_equal(frame["rgb"][:, :, 0], frame["depth"])


if __name__ == "__main__":
    unittest.main()
