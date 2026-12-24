"""Offline regression suite. No UR controller, cameras or driver installation."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace
import numpy as np

from backends.stand import hardware
from backends.stand.servo import Servo, register, GAPS, validate_path
from backends.stand.jog.motion import OFFSET
from runtime.stand import Proxy
from backends.stand.channel import Channel
from backends.stand.servo import feedback
from sorbonne_control.control import HOME
from service import dispatch, projects

Q = HOME[:6]


def jaw(pos, **extra):
    return dict(dict(ACT=1, STA=3, FLT=0, COU=0, OBJ=3, GTO=1, POS=pos,
                     PRE=pos, SPE=12, FOR=0), **extra)


class FakeFeed:
    age = .07
    errors = {}
    stopped = False
    q = Q.copy()

    def latest(self):
        now = time.monotonic()
        return dict(state=dict(q=self.q, v=np.zeros(6), t=now, age=.002, offset=OFFSET,
                               normal=True, safety_bits=1, running=False),
                    wrist=dict(q_image=self.q, T_base_camera=np.eye(4), age=self.age,
                               rgb=np.zeros((4,4,3),np.uint8), t=now-self.age))


class Station(unittest.TestCase):
    def setUp(self):
        self.feed = FakeFeed()
        self.reg = jaw(register(0))
        self.writes = []
        self.grip = SimpleNamespace(SPEED=12, sample_state=lambda *a:self.reg, run_station=self.move)
        self.driver = Mock()
        self.start_patch(hardware, "drivers", return_value=(self.driver, self.grip, {}))
        self.start_patch(hardware, "preflight")
        self.start_patch(hardware.stand, "still", side_effect=lambda: dict(q=self.feed.q))
        self.start_patch(hardware.time, "sleep")
        self.hw = hardware.Hardware(self.feed, ["wrist"])
        self.proxy = Proxy(self.hw, ["wrist"], 15, lambda *a, **k:None)
        self.addCleanup(self.proxy.close)
        self.start_patch(hardware.Hardware, "connect", side_effect=AssertionError("offline"))
        with patch.object(self.hw, "prepare_home", return_value=Q.copy()):
            self.proxy.initialize()
        self.feed.age = 0

    def start_patch(self, obj, name, **kwargs):
        p = patch.object(obj, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def move(self, robot, q, step, prev, **kw):
        assert self.reg["POS"] == prev and abs(step-prev)<=45
        self.writes.append(step)
        self.reg = jaw(step)
        return self.reg

    def stationary_jaw(self, width):
        # Regression coverage for the separate stationary driver.
        goal = register(width)
        while abs(goal-self.hw.pos)>1 and not (self.hw.contact and goal>=self.hw.pos):
            self.hw.move_jaw(Q, int(np.clip(goal,self.hw.pos-45,self.hw.pos+45)))

    def test_home_in_tolerance_does_not_move(self):
        self.reg = jaw(3)
        self.feed.q = Q + .001
        self.hw.pos = None
        with patch.object(self.proxy.servo, 'session') as execute:
            self.proxy.initialize()
            execute.assert_not_called()
        np.testing.assert_array_equal(self.proxy.state['q'], self.feed.q)
        self.assertFalse(self.writes)

    def test_missing_camera_reports_background_error(self):
        self.feed.feed_status = lambda: {"right":dict(
            device="/dev/video4", error="video device unavailable")}
        rows = self.feed.latest()
        with patch.object(self.feed, "latest", return_value=rows), \
                patch.object(hardware.time, "monotonic", side_effect=[0.,11.]):
            with self.assertRaisesRegex(TimeoutError, "right /dev/video4 .*video device unavailable"):
                hardware.Hardware(self.feed, ["wrist", "right"])
        self.assertFalse(self.writes)

    def test_no_samples_names_every_missing_stream(self):
        self.feed.feed_status = lambda: {}
        with patch.object(self.feed,"latest",return_value={}), \
                patch.object(hardware.time,"monotonic",side_effect=[0.,11.]):
            with self.assertRaisesRegex(TimeoutError, "state .*wrist .*left "):
                hardware.Hardware(self.feed, ["wrist", "left"])
        self.assertFalse(self.writes)

    def test_home_requires_empty_gripper(self):
        self.feed.q = Q + .01
        self.hw.pos = None
        self.reg = jaw(174, PRE=215, OBJ=2)
        with patch.object(self.proxy.servo, 'session') as execute:
            for held in (False, True):
                self.hw.contact = held
                with self.assertRaises(RuntimeError):
                    self.proxy.initialize()
            execute.assert_not_called()
        self.assertFalse(self.writes)

    def test_home_rejects_collision_inside_path(self):
        # Both endpoints are valid. The wrist crosses the forearm in between.
        self.feed.q = np.array([2.101, -1.572, 2.782, 2.138, .116, 3.758])
        a, b = [feedback(q, self.hw.pos) for q in (self.feed.q, Q)]
        guard = self.proxy.servo.g
        self.assertFalse(guard.path(a,a) or guard.path(b,b))
        self.assertTrue(guard.path(a,b))
        self.hw.pos = None
        with patch.object(self.proxy.servo, 'session') as execute:
            with self.assertRaisesRegex(ValueError, 'forearm_link'):
                self.proxy.initialize()
            execute.assert_not_called()
        self.assertFalse(self.writes)

    def test_home_arrival_uses_fresh_telemetry(self):
        self.feed.q = Q.copy()
        self.feed.q[4] += .12
        self.hw.pos = None
        def fake_session(hw, watch, update, fetch, finish, deadline, events):
            job, = fetch()
            initial, goals, _ = job['plan'].result()
            np.testing.assert_array_equal(initial[:6], self.feed.q)
            np.testing.assert_allclose(goals[-1,:6], Q)
            np.testing.assert_array_equal(goals[:,6], initial[6])
            finish(job, 'succeeded')
            return dict(q=Q)
        with patch.object(self.proxy.servo, 'session', side_effect=fake_session):
            with self.assertRaisesRegex(RuntimeError, "Рука сместилась из HOME|No measured home arrival"):
                self.proxy.initialize()
        self.assertFalse(self.writes)

    def test_home_pause_precedes_stationary_and_jaw(self):
        self.feed.q = Q.copy()
        self.feed.q[4] += .12
        self.hw.pos = None
        self.reg = jaw(40)
        trace = []
        def session(hw, watch, update, fetch, finish, deadline, events):
            job, = fetch()
            self.feed.q = Q.copy()
            finish(job, "succeeded")
            trace.append("stopped")
        self.proxy.log = lambda kind, **kw: trace.append(kind)
        def still():
            trace.append("check")
            return dict(q=self.feed.q)
        with patch.object(self.proxy.servo, "session", side_effect=session), \
                patch.object(hardware.stand, "still", side_effect=still), \
                patch.object(hardware.time, "sleep", side_effect=lambda dt: trace.append(dt)):
            self.proxy.initialize()
        post = trace[trace.index("stopped")+1:]
        self.assertEqual(post[:102], ["home_settle"] + [.025]*100 + ["check"])
        self.assertEqual(post.count(.025), 100)
        self.assertEqual([x for x in post if isinstance(x,str)],
                         ["home_settle","check","home_arrival","check","home_open","check","start"])
        self.assertEqual(self.writes, [0])

    def test_home_wait_interruptible(self):
        def cancel(dt):
            self.proxy.closed.set()
        with patch.object(hardware.time, "sleep", side_effect=cancel) as pause:
            with self.assertRaisesRegex(RuntimeError, "Participant disconnected"):
                self.hw.wait_home_rest(self.proxy.log, after_move=True)
        self.assertEqual(pause.call_count, 1)
        self.assertFalse(self.writes)

    def test_jaw_feedback_and_capture(self):
        self.stationary_jaw(.045)
        self.assertEqual(self.writes, [181,159])
        self.feed.age = .07
        obs = self.proxy.observe()
        self.assertAlmostEqual(obs["gripper_width"],GAPS[159])
        self.assertAlmostEqual(obs["time"]-obs["image_age"],obs["frames"]["wrist"]["capture"])
        self.assertEqual(obs["image"].dtype, np.uint8)
        np.testing.assert_array_equal(obs["q_image"],Q)

    def test_rgbd_contract_at_max_opening(self):
        from sorbonne_control.api import validate_observation, OBSERVATION_FIELDS
        from rig import profile
        w, h = profile()["wrist"]["size"]
        rows = self.feed.latest()
        rows["wrist"].update(rgb=np.zeros((h, w, 3), np.uint8),
                             depth=np.ones((h, w), np.float32))
        self.hw.pos = 3
        with patch.object(self.feed, "latest", return_value=rows):
            obs = self.proxy.snapshot()
        self.assertEqual(self.hw.pos, 3)
        self.assertGreater(GAPS[3], .14)
        self.assertEqual(obs["gripper_width"], .14)
        validate_observation({k:obs[k] for k in OBSERVATION_FIELDS}, ["wrist"])
        self.assertEqual(set(obs["camera_info"]["wrist"]),
                         {"size", "depth_size", "depth_scale", "depth_aligned_to_rgb",
                          "K", "D", "T_base_camera"})

    def test_contact_and_release(self):
        self.stationary_jaw(.045)
        def contact(*args, **kw):
            self.reg = jaw(174, PRE=args[2], OBJ=2)
            return self.reg
        self.grip.run_station = Mock(side_effect=contact)
        self.stationary_jaw(.01)
        self.assertEqual(self.hw.pos,174)
        self.stationary_jaw(.01)
        self.assertEqual(self.grip.run_station.call_count,1)
        self.grip.run_station = Mock(side_effect=self.move)
        self.stationary_jaw(.045)
        self.assertTrue(self.grip.run_station.call_args.kwargs["release"])

    def test_interrupted_jaw_is_not_an_arrival(self):
        g = jaw(62, PRE=93, GTO=0, OBJ=0, COU=0, SPE=242, FOR=48)
        with self.assertRaisesRegex(RuntimeError, "POS=62, PRE=93, GTO=0"):
            hardware.check_jaw(g, False)
        with self.assertRaisesRegex(RuntimeError, "FLT=0x0E"):
            hardware.check_jaw(dict(g, FLT=14), False)

    def test_interrupted_home_requires_explicit_consent_and_stable_samples(self):
        g = jaw(62, PRE=93, GTO=0, OBJ=0, COU=0, SPE=242, FOR=48)
        self.grip.sample_state = Mock(return_value=g)
        self.hw.pos = None
        with self.assertRaisesRegex(RuntimeError, "POS=62"):
            self.hw.stationary()
        self.hw.resume_idle = True
        self.grip.sample_state.reset_mock()
        with patch.object(self.proxy.servo, "session") as session:
            self.hw.stationary()
            session.assert_not_called()
        self.assertEqual(self.grip.sample_state.call_count, 3)
        self.assertEqual(self.hw.pos, 62)
        self.assertFalse(self.hw.resume_idle)
        self.hw.stationary()
        self.assertEqual(self.grip.sample_state.call_count, 4)
        with self.assertRaisesRegex(RuntimeError, "POS=62"):
            self.hw.stationary()
        self.assertFalse(self.writes)

    def test_interrupted_preflight_rejects_changes_and_contact(self):
        g = jaw(62, PRE=93, GTO=0, OBJ=0, COU=0, SPE=242, FOR=48)
        for override in (dict(POS=63), dict(GTO=1), dict(PRE=120), dict(OBJ=2),
                         dict(COU=1), dict(ACT=0), dict(FLT=14), dict(SPE=12)):
            self.hw.pos = None
            self.hw.resume_idle = True
            self.grip.sample_state = Mock(side_effect=[g, dict(g, **override), g])
            with self.assertRaises(RuntimeError):
                self.hw.stationary()
        self.hw.resume_idle = True
        self.feed.q = Q + .01
        self.grip.sample_state = Mock(return_value=g)
        with self.assertRaisesRegex(RuntimeError, "HOME"):
            self.hw.stationary()
        self.assertFalse(self.writes)

    def test_recover_open_then_settle_before_policy(self):
        self.hw.pos = None
        self.reg = jaw(62, PRE=93, GTO=0, OBJ=0, COU=0, SPE=242, FOR=48)
        self.hw.resume_idle = True
        self.grip.run_station = Mock(side_effect=self.move)
        events = []
        self.proxy.log = lambda kind, **kw: events.append(kind)
        with patch.object(hardware.time, "sleep") as pause:
            self.proxy.initialize()
        self.assertEqual(self.writes, [17, 0])
        self.assertTrue(self.grip.run_station.call_args_list[0].kwargs["resume_open"])
        self.assertFalse(self.grip.run_station.call_args_list[1].kwargs["resume_open"])
        self.assertEqual(events, ["home_open", "home_open", "home_settle", "start"])
        self.assertEqual(sum(call.args == (.025,) for call in pause.call_args_list), 100)
        self.assertEqual(self.hw.pos, 0)
        self.assertIsNone(self.hw.interrupted)

    def test_home_refuses_bad_opening_readback(self):
        self.grip.run_station = Mock(return_value=jaw(181, SPE=242, FOR=48))
        with self.assertRaisesRegex(RuntimeError, "Unconfirmed"):
            self.proxy.initialize()
        self.assertEqual(self.grip.run_station.call_count, 1)

    def test_home_sweep_block_prevents_open(self):
        guard = Mock()
        guard.path.return_value = "collision"
        with self.assertRaisesRegex(RuntimeError, "свободного пути"):
            self.hw.prepare_home(Q, guard, self.proxy.log)
        self.assertFalse(self.writes)

    def test_incomplete_or_faulted(self):
        for g in ({}, jaw(12, FLT=1), jaw(12, ACT=0), jaw(12, OBJ=1)):
            with self.assertRaises(RuntimeError):
                hardware.check_jaw(g, False)
        self.grip.run_station = Mock(return_value=jaw(181,FOR=7))
        with self.assertRaises(RuntimeError):
            self.stationary_jaw(.045)
        self.assertEqual(self.grip.run_station.call_count,1)

    def test_stale(self):
        self.feed.age = .4
        with self.assertRaises(RuntimeError):
            self.stationary_jaw(.045)
        self.assertFalse(self.writes)

    def test_interlocks(self):
        self.feed.q = Q+.01
        with self.assertRaises(RuntimeError):
            self.proxy.cycle()
        self.feed.q = Q
        self.proxy.call('send', channel='gripper',id='g',width=.045)
        self.proxy.call('send',cancel='g')
        self.assertTrue(self.proxy.fetch()[0]['cancel'].is_set())
        self.proxy.alive = lambda:False
        with self.assertRaises(RuntimeError):
            self.proxy.watch()
        self.assertFalse(self.writes)

    def test_invalid_commands(self):
        for kw in [dict(deadline=-1),dict(expected_start=Q+.1),dict(t=[0]),dict(q=[Q+7]),
                   dict(t=[.001]),dict(t=[float("nan")]),dict(q=[Q*np.nan])]:
            cmd = dict(channel="arm", t=[1],q=[Q+.01])
            cmd.update(kw)
            with self.assertRaises(ValueError):
                self.proxy.check_deadline(cmd)
                self.proxy.planner.plan(Q,self.hw.pos,cmd)
        self.assertFalse(self.writes)

    def test_busy_and_duplicate(self):
        proxy = self.proxy
        for key in ["a","a","b"]:
            proxy.call("send",channel="gripper",width=.03,id=key)
        self.assertEqual(list(proxy.pending),['gripper'])
        self.assertEqual(proxy.call("status",id="b")["status"],"rejected")
        self.assertTrue(proxy.call("send",cancel="a"))
        self.assertFalse(self.writes)

    def test_feedback_and_fault(self):
        c = Channel()
        def poll(t, seq, pos, obj, phase, beat):
            return c.read(dict(t=t,jaw=(seq,pos,obj,phase,beat)),self.hw)
        self.assertFalse(poll(0,0,226,3,1,1))
        c.send(.01,226,181)
        self.assertFalse(poll(.1,0,226,3,1,2))
        self.assertFalse(poll(.2,1,200,0,2,3))
        self.assertEqual(self.proxy.observe()['gripper_width'],GAPS[200])
        self.assertTrue(poll(.3,1,181,3,3,4))
        c.send(.31,181,215)
        self.assertTrue(poll(.4,2,191,2,3,5))
        self.assertTrue(self.hw.contact)
        c.send(.5,191,170)
        self.assertTrue(poll(.6,3,170,3,3,6))
        self.assertFalse(self.hw.contact)
        with self.assertRaises(RuntimeError):
            poll(1.2,3,170,3,3,6)

    def test_concurrent_channels(self):
        p = self.proxy
        p.call("send",channel="arm",t=[1.],q=[Q+.001],id="a")
        p.call("send",channel="gripper",width=.04,id="g")
        p.call("send",channel="arm",t=[1.],q=[Q+.001],id="b")
        self.assertEqual(p.ids["b"]["status"],"rejected")
        p.active["arm"]["plan"].result()
        a,g=p.fetch()
        self.assertTrue(p.call("send",cancel="g"))
        self.assertFalse(a["cancel"].is_set())
        p.complete(g,"canceled")
        self.assertEqual(p.ids['g']['status'],'canceled')
        self.assertEqual(p.ids['a']['status'],'running')
        p.complete(a,"succeeded")
        self.assertEqual(p.ids['a']['status'],'running')
        with patch.object(p.servo,'session',return_value=dict(q=Q)), patch.object(p,'settle') as settle:
            p.cycle()
            settle.assert_called_once()
        self.assertEqual(p.ids['a']['status'],'succeeded')

    def test_fixed_aperture(self):
        d=self.proxy.servo
        d.hw=self.hw
        d.arm=dict(id="a")
        d.g.interval=None
        with self.assertRaises(ValueError):
            d.begin_jaw(dict(q=Q),dict(goal=181))
        x = feedback(Q,self.hw.pos)
        d.g.interval=(x[6],x[6])
        self.assertFalse(d.g.path(x,x))
        self.assertTrue(d.g.path(x,x+10))

    def test_operator_gate(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            project = folder/"test.zip"
            projects.pack(Path("examples/portable"),project,"snowmen","Test","agent.py:policy","policy",[])
            args = SimpleNamespace(project=project, out=folder/"out", backend="real", limit=3., recording=None)
            with patch.object(dispatch.sys, "stdin") as stdin, patch.object(dispatch,"execute") as run:
                stdin.isatty.return_value = False
                with self.assertRaises(PermissionError):
                    dispatch.dispatch(args)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
