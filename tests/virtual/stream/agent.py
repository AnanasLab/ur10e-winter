"""Pack for *virtual tests only*. No cameras, no device access in this project."""
import time

origin = None
stage = 0


def policy(obs):
    global origin, stage
    if origin is None:
        origin = obs['q'].copy()
    delta = obs['q'][5]-origin[5]
    speed = obs['dq'][5]
    q = origin.copy()
    if stage == 0 and delta > .010 and speed > .08:
        assert delta < .09
        stage = 1
    if stage == 0:
        q[5] += .09
        return q, .080
    if stage == 1 and speed < -.08:
        # Keep moving on the accepted return target, drop this late finish.
        stage = 2
        time.sleep(.31)
        return {'finish': True}
    if stage == 2 and abs(delta+.030)<.001 and abs(speed)<.001 and abs(obs['gripper_width']-.025)<.0015:
        return {'finish': True}
    q[5] -= .030
    return q, .025


def run(env):
    obs, _ = env.reset()
    while True:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            assert terminated and not truncated
            return
        if isinstance(action,dict) and action.get('finish'):
            assert not info['accepted'] and info['reason']=='late'
        else:
            assert info['accepted'] and 'motion_blocked' in info
