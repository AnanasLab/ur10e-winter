"""Reset after a non-home episode. No user decision before HOME."""
import numpy as np
from sdk import make,specification
import sys
spec=specification()
with make('snowmen',engine=sys.argv[1],quality='off',limit=2.) as env:
    obs,_=env.reset(seed=6)
    assert obs["gripper_width"] == .14, obs["gripper_width"]
    assert np.isclose(obs['q'][4],np.pi/2)
    q=obs["q"].copy()
    q[4]+=.12
    while obs['time']<.85:
        obs,*_=env.step((q,.05))
    print("before reset",np.rad2deg(obs['q']),obs["gripper_width"])
    assert abs(q[4]-obs['q'][4])<.002
    obs,_=env.reset(seed=6)
    assert obs["gripper_width"] == .14, obs["gripper_width"]
    np.testing.assert_array_equal(obs['q'],spec['home'])
    assert obs['tick']==0 and obs['time']==0 and not obs['dq'].any()
    print("reset OK",np.rad2deg(obs['q']),obs['time'])
