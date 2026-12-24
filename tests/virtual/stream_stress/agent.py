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
    if stage == 0 and speed > .08:
        # Deliberately submit a late finish. A correct executor drops it and
        # keeps tracking the previous target while the policy is unavailable.
        stage = 1
        time.sleep(.31)
        return {'finish': True}
    if stage == 1 and delta > .08 and speed > .08:
        assert delta < .55
        stage = 2
    if stage < 2:
        q[5] += .55
        return q, .080
    if stage == 2 and speed < -.08:
        stage = 3
    if stage == 3 and abs(delta+.030)<.001 and abs(speed)<.001 and abs(obs['gripper_width']-.025)<.0015:
        return {'finish': True}
    q[5] -= .030
    return q, .025
