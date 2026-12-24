"""Simulation-only exercise of the public interface and terminal transition."""
import numpy as np
from sdk import specification, snow_mesh, action

def run(env):
    obs, info = env.reset()
    home=obs['q'].copy()
    spec=specification()
    np.testing.assert_allclose(home,spec["home"],atol=.002)
    assert info['task'] in spec['tasks']
    assert len(snow_mesh('base')[0])
    assert len(obs['images'])==4 and set(obs['images'])==set(obs['frames'])
    assert 'seed' not in info and 'score' not in obs
    while True:
        t=obs['time']
        q=home.copy()
        q[5]+=.055*np.sin(t*3)
        obs,reward,term,trunc,info=env.step(action(q,.045+.02*np.sin(t*2)))
        assert obs['time']>=t
        if term or trunc:
            assert trunc and not term
            return
