"""Deterministic arm-reference and policy checks. No sockets or station needed."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import time

import numpy as np
from backends.stand.stream import Stream
from backends.stand.servo import register, feedback
from runtime.stand import Proxy
from sorbonne_control.control import Controller, HOME, target, PROFILE

Q = HOME[:6]


class Streaming(unittest.TestCase):
    def setUp(self):
        hw = SimpleNamespace(pos=register(0.), check=lambda:None,
                             stationary=lambda:Q.copy(), contact=False)
        self.rows = []
        self.proxy = Proxy(hw, [], 10, lambda ev, **kw:self.rows.append((ev,kw)),
                           render=lambda q: {})
        self.addCleanup(self.proxy.close)
        self.proxy.initialize()
        self.s = Stream(self.proxy)
        self.start = feedback(Q,hw.pos)
        self.s.reset(self.start)
        self.s.channel.ready = True
        self.proxy.state['t'] = 1.
        self.sent = []

    def step(self, dest, jaw=None, measured=None):
        c = self.s.c
        x = measured if measured is not None else c.x
        def emit(q, **kw):
            self.sent.append(q)
            return True
        self.s.drive(x,c.v[:6],(dest, self.proxy.hw.pos if jaw is None else jaw),
                     deadline=None, publish=emit)

    def test_move_reverse_without_stop_between_updates(self):
        sim = Controller()
        self.addCleanup(sim.close)
        sim.reset(self.start)
        turn, back = Q.copy(),Q.copy()
        turn[5] += .55
        back[5] -= .030
        for n in range(270):
            dest = turn if n<40 else back
            self.step(dest)
            origin, tick = (Q, n) if n < 40 else (turn, n - 40)
            ref = origin + (dest - origin) * min(1., (tick + 1) / 25)
            sim.step(target(ref,0.))
            np.testing.assert_allclose(sim.x[:6],self.sent[-1],atol=1.e-12,rtol=0.)
            if n==40:
                self.assertGreater(self.s.c.v[5],0.)
        np.testing.assert_allclose(self.sent[-1],back,atol=1.e-12)
        self.assertLess(max(v[5] for v in self.sent),turn[5])
        self.assertLessEqual(max(abs(np.diff(np.array(self.sent)[:,5]))),.75*.008+1.e-10)

    def test_sim_and_stream_same_ticks(self):
        from sorbonne_control.environment import Env
        # Ideal feedback isolates target generation from hardware tracking lag.
        with Env(engine="mujoco", quality="off") as env:
            env.reset()
            self.s.reset(feedback(Q, register(.14)))
            self.proxy.hw.pos = register(.14)
            for delta, count in ((.02, 11), (-.01, 7), (-.01, 24), (0., 40)):
                dest = Q.copy()
                dest[5] += delta
                env.set_target(dest, .14)
                for _ in range(count):
                    self.step(dest)
                    env.advance()
                    np.testing.assert_array_equal(self.s.arm_target.current, env.arm_target.current)
                    np.testing.assert_allclose(self.sent[-1], env.controller.x[:6], rtol=0., atol=1e-12)
            self.s.reset(self.start)
            np.testing.assert_array_equal(self.s.arm_target.current, Q)

    def test_tracking_feedback(self):
        # The previous reference, acceleration and reaction interval are
        # identical in each pair. With encoder lag, slow the feed before
        # tripping either joint tracking or the linear TCP speed monitor.
        for joint, v, lag in [(5,.6,.020),(0,.45,.015)]:
            q = Q.copy()
            q[joint] += .2
            c = self.s.c
            speeds = []
            for delay in (False,True):
                self.s.reset(self.start)
                # Exercise the lag governor with the full reference in force.
                for _ in range(25):
                    self.s.arm_target.advance(q)
                c.v[joint] = v
                x = c.x.copy()
                dq = c.v[:6].copy()
                if delay:
                    x[joint] -= lag
                    dq[joint] -= .1
                self.s.drive(x,dq,(q,self.proxy.hw.pos),deadline=None,
                             publish=lambda q, **kwargs:True)
                speeds.append(c.v[joint])
            self.assertLess(speeds[1], speeds[0])
            self.assertAlmostEqual(speeds[0],v+PROFILE.joint_accel*PROFILE.dt)
            self.assertGreaterEqual(speeds[1],v-PROFILE.joint_brake*PROFILE.dt-1.e-10)

    def test_measured_guard(self):
        x = self.start.copy()
        x[5] += .04
        with self.assertRaisesRegex(RuntimeError,'Tracking error'):
            self.step(Q,measured=x)
        self.assertFalse(self.sent)

    def test_open_observation_round_trip(self):
        for pos in range(6):
            with self.subTest(pos=pos):
                self.proxy.hw.pos = pos
                self.s.reset(feedback(Q, pos))
                width = self.proxy.snapshot()["gripper_width"]
                self.assertEqual(width, .14)
                for _ in range(3):
                    self.step(Q, register(width))
                self.assertEqual(self.s.channel.request, (0, 0, 0))
                self.assertIsNone(self.s.channel.since)
                self.assertEqual(self.proxy.hw.pos, pos)
        # A distinct, narrower goal still starts a real transaction.
        self.step(Q, register(.135))
        self.assertEqual(self.s.channel.request, (1, register(.135), 5))

    def test_open_pending_and_contact(self):
        hw = self.proxy.hw
        hw.pos = 2
        self.s.reset(feedback(Q, 2))
        self.step(Q, register(.08))
        self.assertEqual(self.s.channel.request, (1, 47, 2))
        self.step(Q, register(.14))
        self.assertEqual(self.s.channel.request, (1, 47, 2))
        self.assertIsNotNone(self.s.channel.since)
        self.proxy.reference = (Q, register(.14))
        self.s.tick(dict(t=1.1, jaw=(1, 32, 2, 3, 2), v=Q*0, q=Q))
        self.assertTrue(hw.contact)
        self.step(Q, register(.14))
        self.assertEqual(self.s.channel.request, (2, register(.14), 32))

    def test_async_hold_open(self):
        servo = self.proxy.servo
        servo.hw = self.proxy.hw
        servo.hw.pos = 2
        servo.arm = None
        servo.begin_jaw(dict(q=Q), dict(goal=register(.14)))
        self.assertEqual(servo.goal, 2)
        servo.begin_jaw(dict(q=Q), dict(goal=register(.10)))
        self.assertEqual(servo.goal, register(.10))

    def test_jaw_replacement_after_ack(self):
        q = Q.copy()
        q[5] += .3
        self.step(q,100)
        request = self.s.channel.request
        self.assertEqual(request,(1,181,226))
        self.step(q,220)
        self.assertEqual(self.s.channel.request,request)
        self.proxy.reference = (q,220)
        self.s.tick(dict(t=1.1,jaw=(1,181,3,3,2),v=self.s.c.v[:6],q=self.s.c.x[:6]))
        self.step(q,220)
        self.assertEqual(self.s.channel.request,(2,220,181))
        self.assertGreater(self.s.c.v[5],0.)

    def test_no_jaw_feedback_no_motion(self):
        self.s.channel.ready = False
        self.step(Q+.02,100)
        np.testing.assert_array_equal(self.sent[-1],Q)
        self.assertIsNone(self.s.channel.since)

    def test_late_first_result_does_not_start_or_end_a_session(self):
        seen = []
        def infer(obs):
            seen.append(obs['time'])
            if len(seen)==1:
                time.sleep(.28)
                return dict(q_target=Q+.1,gripper_width=.1)
            return dict(finish=True)
        with ThreadPoolExecutor(1) as pool, patch.object(Stream,'session') as session:
            proc=SimpleNamespace(infer=infer,pool=pool,p=SimpleNamespace(poll=lambda:None))
            self.proxy.policy(proc)
            session.assert_not_called()
        self.assertEqual(len(seen),2)
        self.assertGreaterEqual(seen[1]-seen[0],.25)
        self.assertEqual(self.proxy.missed_deadlines,1)
        self.assertEqual(self.rows[1][1]['rejected'],'timeout')

    def test_gym_transition_and_terminal_observation(self):
        def infer(obs):
            if '_transition' not in obs:
                time.sleep(.28)
                return dict(q_target=Q+.1,gripper_width=.1)
            reward, terminated, truncated, info = obs['_transition']
            self.assertEqual((reward,terminated,truncated),(0.,False,False))
            self.assertFalse(info['accepted'])
            self.assertEqual(info['reason'],'late')
            return dict(finish=True)
        with ThreadPoolExecutor(1) as pool, patch.object(Stream,'session') as session:
            proc=SimpleNamespace(infer=infer,pool=pool,p=SimpleNamespace(poll=lambda:None))
            result=self.proxy.run(proc,'gym')
            session.assert_not_called()
        self.assertEqual(result['termination'],'finished')
        self.assertFalse(self.proxy.terminal_pending)
        self.assertNotIn('_transition',self.proxy.terminal_obs)
        self.assertTrue(self.proxy.step_info['accepted'])

    def test_gym_timelimit_with_pending_worker(self):
        def infer(obs):
            time.sleep(.18)
            return dict(q_target=Q+.1,gripper_width=.1)
        self.proxy.limit = .06
        with ThreadPoolExecutor(1) as pool, patch.object(Stream,'session') as session:
            proc=SimpleNamespace(infer=infer,pool=pool,p=SimpleNamespace(poll=lambda:None))
            result=self.proxy.run(proc,'gym')
            session.assert_not_called()
        self.assertEqual(result['termination'],'time_limit')
        self.assertTrue(self.proxy.terminal_pending)
        self.assertNotIn('_transition',self.proxy.terminal_obs)

    def test_sdk_observation_cadence(self):
        from sdk import specification
        from sorbonne_control.environment import POLICY_HZ as _POLICY_HZ
        self.assertEqual(_POLICY_HZ, specification()["clock"]["observation_hz"])
        self.assertEqual(_POLICY_HZ, 5)
        seen = []
        def infer(obs):
            seen.append(obs["time"])
            return dict(finish=True) if len(seen) == 3 else dict(q_target=Q, gripper_width=.04)
        def session(poll):
            while poll() is not None:
                time.sleep(.002)
            return self.proxy.state
        with ThreadPoolExecutor(1) as pool, patch.object(Stream, "session", side_effect=session):
            proc = SimpleNamespace(infer=infer, pool=pool, p=SimpleNamespace(poll=lambda:None))
            self.proxy.policy(proc)
        np.testing.assert_allclose(seen, [0., .2, .4], atol=.05, rtol=0.)

    def test_clock_boundaries(self):
        from sorbonne_control.environment import next_policy_time, next_policy_tick, HZ
        start = 1234567.0
        for slot in range(420 * 5):
            boundary = start + slot / 5
            tick = slot * 25
            self.assertEqual(next_policy_time(start, boundary), start + (slot + 1) / 5)
            self.assertEqual(next_policy_tick(tick), tick + 25)
            self.assertEqual(next_policy_tick(tick + 24), tick + 25)
            self.assertEqual(next_policy_time(start, boundary + .24), start + (slot + 2) / 5)
            self.assertEqual(next_policy_tick(tick + round(.24 * HZ)), tick + 50)

    def test_episode_expiry(self):
        self.proxy.until = time.monotonic()
        self.proxy.policy(SimpleNamespace(p=SimpleNamespace(poll=lambda:None)))
        self.assertEqual(self.proxy.termination,'time_limit')


if __name__ == '__main__':
    unittest.main(verbosity=2)
