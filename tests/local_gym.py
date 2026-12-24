"""Offline smoke test on a local Python with Gymnasium and MuJoCo installed."""
from sdk.gymnasium_env import WinterEnv
import numpy as np
for task in ('tree','snowmen','ornaments'):
    with WinterEnv(task,engine='mujoco',quality='off',limit=.25,render_mode=None) as env:
        obs,info=env.reset(seed=6)
        assert env.observation_space.contains(obs)
        act={'q_target':obs['q'],'gripper_width':np.asarray(.04)}
        assert env.action_space.contains(act)
        while True:
            obs,r,term,trunc,info=env.step(act)
            assert env.observation_space.contains(obs)
            if trunc or term:break
        assert trunc and not term
        obs,info=env.reset(seed=6)
        assert env.observation_space.contains(obs)
        obs,r,term,trunc,info=env.step({'finish':True})
        assert term and not trunc
        print(task,'Gymnasium reset x2, spaces, time_limit, finish OK')
