"""Regression probes for Winter's six workspace faces and three wrist joints."""
import json
from pathlib import Path

import numpy as np
from sorbonne.envelope import HOME_Q, NAMES, envelope
from sorbonne.proximity import StandProbe
from sorbonne_control.control import Controller, HOME, MAX, MIN, poses, target


def check():
    samples = json.loads(Path(__file__).with_name('limits.json').read_text())
    assert set(samples) == set(NAMES)
    probe = StandProbe()
    assert not any('lead' in key for key in probe.names)
    T, low, high = envelope()
    origin = -T[:3, 3] @ T[:3, :3]
    assert np.isclose(high[1] - origin[1], .7)
    assert low[2] == 0 and high[2] == 1.3
    np.testing.assert_allclose(low[:2] - origin[:2], [-.747555, -1.139491], atol=1e-5)
    assert np.isclose(high[0] - origin[0], .752956, atol=1e-5)

    controller = Controller()
    try:
        guard = controller.guard
        assert not guard.path(HOME, HOME)
        np.testing.assert_array_equal(controller.x[:6], HOME_Q)
        np.testing.assert_allclose(np.rad2deg(HOME[3:6]-MIN[3:6]), [67.5, 180, 180])
        np.testing.assert_allclose(np.rad2deg(MAX[3:6]-HOME[3:6]), [67.5, 180, 180])
        np.testing.assert_allclose(np.rad2deg([MIN[4], HOME[4], MAX[4]]), [-90,90,270])
        for joint in range(3, 6):
            for edge, sign in ((MIN, -1), (MAX, 1)):
                x = HOME.copy()
                x[joint] = edge[joint]
                target(x[:6], 0.)
                x[joint] += sign * 1e-6
                assert guard.path(HOME, x) == 'limit'
                assert guard.path(x, HOME) == 'limit'
                with np.testing.assert_raises(ValueError):
                    target(x[:6], 0.)
        for name, pose in samples.items():
            x = np.array(pose)
            part = 'limit_' + name
            hits = probe.query(poses(x), .001)
            assert any(r['part'] == part and r['separation'] < 0 for r in hits), name
            assert part in guard.path(x, x), name
            # A different obstacle may be encountered earlier on the path.
            assert guard.path(HOME, x), name
            print(name, guard.path(x, x))
        controller.reset()
        np.testing.assert_array_equal(controller.x, HOME)
    finally:
        controller.close()


if __name__ == '__main__':
    check()
    print('limits OK')
