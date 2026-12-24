"""Numerical parity, with no simulation process, controller socket or camera."""
from types import SimpleNamespace
import numpy as np
from backends.stand.dual import Planner
from backends.stand.jog.executor import PROGRAM, Link
from backends.stand.servo import register, feedback
from runtime.motion import Motion
from sorbonne_control.control import Controller, PROFILE, MAX, HOME, SPEED, DT, target


def check():
    planner = Planner()
    sim = Controller()
    try:
        for c in (sim, planner.controller):
            assert c.reaction_s == .040
            assert PROFILE.joint_accel == PROFILE.joint_brake == 2.
            assert np.allclose((c.guard.tcp_limit, c.guard.stand_margin, c.guard.self_margin),
                               (.3, .005, .007))
            # With 12 mrad left to the wrist stop, 0.2 rad/s fits a brake
            # alone but cannot also accommodate 40 ms of reaction.
            x = HOME.copy()
            x[5] = MAX[5] - .012
            v = np.zeros(7)
            v[5] = .2
            assert c.braking_path(x, v) == 'limit'
            x[5] -= .015
            assert not c.braking_path(x, v)
        assert not b'@' in PROGRAM
        assert f'actual > {PROFILE.tcp_speed}'.encode() in PROGRAM
        assert f'stopj({PROFILE.joint_brake})'.encode() in PROGRAM
        assert f'> {PROFILE.joint_step + 1e-10}'.encode() in PROGRAM
        # A legal high-rate change on two axes exceeds the old vector limit.
        link = object.__new__(Link)
        link.jaw = None
        link.recipe, link.seq = 1, 21
        link.send = lambda *args, **kw: True
        link.last_goal = HOME[:6].copy()
        assert link.publish(link.last_goal + np.r_[SPEED[:2]*DT, np.zeros(4)])
        with np.testing.assert_raises(ValueError):
            link.publish(link.last_goal + np.r_[PROFILE.joint_step+.0001, np.zeros(5)])
        for w in (.14, 0., .045, 0.):
            end = target(HOME[:6], w)
            for _ in range(220):
                sim.step(end)
            np.testing.assert_allclose(sim.x, end, atol=1e-8)
        # The held position goal must slow progressively, land without
        # reversing, and remove less than one hard brake tick at the end.
        sim.reset()
        goal = HOME.copy()
        goal[5] += 1.3
        rates = [0.]
        for _ in range(500):
            sim.step(goal)
            assert not sim.blocked
            rates.append(sim.v[5])
            if not np.any(sim.v):
                break
        np.testing.assert_allclose(sim.x, goal, rtol=0, atol=1e-10)
        assert rates[-1] == 0 and min(rates) >= 0
        assert np.isclose(max(rates), PROFILE.joint_speed)
        assert max(abs(np.diff(rates))) <= PROFILE.joint_accel*DT + 1e-10
        assert np.all(np.diff(rates[np.argmax(rates):]) <= 1e-10)
        assert 0 < rates[-2] < PROFILE.joint_brake*DT
        m = Motion(SimpleNamespace(controller=sim, tick=0))
        rng = np.random.default_rng(42)
        accepted = 0
        for n in range(120):
            pos = register((0.,.045,.14)[n%3])
            q = HOME[:6].copy()
            sim.reset(feedback(q,pos))
            dest = q + rng.uniform(-.45,.45,6)
            if n%2:
                dest[:5] = q[:5]
            duration = rng.uniform(.25,2.2)
            cmd = dict(id=str(n),channel='arm',q=[dest],t=[duration])
            result = m.submit(cmd)
            try:
                _, goals, interval = planner.plan(q,pos,cmd)
            except ValueError as exc:
                assert result['status']=='rejected' and result['reason']==str(exc), (n,result,exc)
            else:
                assert result['status']=='running', (n,result)
                assert m.fixed_jaw == (interval is None)
                planned = q + np.cumsum(np.array(m.paths),axis=0)*DT
                np.testing.assert_allclose(planned,goals[:,:6],rtol=0,atol=1e-12)
                m.finish('arm','succeeded')
                accepted += 1
        assert 0 < accepted < 120
        print(f"Matched 120/120 trajectories, {accepted} accepted, {120-accepted} rejected")
    finally:
        planner.close()
        sim.close()


if __name__ == '__main__':
    check()
