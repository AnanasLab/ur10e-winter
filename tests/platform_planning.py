"""Validate the duck-typed cuRobo adapter with a real Winter simulation."""
from types import SimpleNamespace
import sys
import numpy as np
from planning import follow_curobo, from_curobo
from sorbonne_control import Env
from runtime.motion import Motion
from sorbonne.model import JOINTS, Q0
from sorbonne_control.control import DT, MAX


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def result(q):
    plan = SimpleNamespace(position=Tensor(q[None, :, ::-1]), joint_names=JOINTS[::-1])
    return SimpleNamespace(success=Tensor([True]), interpolation_dt=Tensor(.005),
                           get_interpolated_plan=lambda: plan)


def check(engine):
    q = Q0.copy()
    turn = q.copy()
    turn[5] += .12
    end = q.copy()
    end[5] -= .07
    path = np.vstack([np.linspace(q, turn, 51), np.linspace(turn, end, 51)[1:]])
    motion = result(path)
    times, angles = from_curobo(motion)
    np.testing.assert_allclose(angles, [q, turn, end])
    assert times[0] == 0 and np.all(np.diff(times) > .25)
    np.testing.assert_allclose(times/DT, np.round(times/DT))
    np.testing.assert_array_equal(from_curobo(motion, tolerance=0)[1], path)

    bad = result(path)
    bad.success = Tensor([False])
    unnamed = result(path)
    unnamed.get_interpolated_plan().joint_names = None
    np.testing.assert_allclose(from_curobo(unnamed, joint_names=JOINTS[::-1])[1], angles)
    for x in (unnamed, bad, result(path[:1]), result(path*np.nan), result(path+MAX[:6])):
        with np.testing.assert_raises(ValueError):
            from_curobo(x)
    with np.testing.assert_raises(ValueError):
        from_curobo(motion, dt=0)

    with Env(engine=engine, quality='off') as env:
        env.reset()
        runtime = Motion(env)
        def submit(t, q, deadline=None):
            return runtime.submit(dict(id=str(len(runtime.ids)), channel='arm',
                                       q=q, t=t, deadline=deadline))
        arm = SimpleNamespace(follow_trajectory=submit)
        info = follow_curobo(arm, motion)
        assert info['status'] == 'running', info
        for _ in range(info['ticks']):
            runtime.step()
        assert runtime.ids[info['id']]['status'] == 'succeeded', runtime.ids
        np.testing.assert_allclose(env.observe()['q'], end, atol=1e-6)
        stale = follow_curobo(arm, motion)
        assert stale['status'] == 'rejected' and stale['reason'] == 'stale start', stale
    print('planning OK', engine, len(path), 'samples ->', len(times), 'waypoints', times)


if __name__ == '__main__':
    check(sys.argv[1] if len(sys.argv) > 1 else 'mujoco')
