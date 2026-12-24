"""Stable control API validation tests."""
import numpy as np
from sorbonne_control.api import Action, API_VERSION, action, validate_observation

def test_action():
    q=np.zeros(6)
    assert API_VERSION == "winter-control-v1"
    a=action((q, .04))
    assert isinstance(a, Action) and not a.finish
    assert not a.q_target.flags.writeable
    assert action({"finish": True}) == Action(None, None, True)
    for value in ((np.zeros(5), .04), (q, -.01), (q, .2), (q, float("nan"))):
        try: action(value)
        except ValueError: pass
        else: raise AssertionError("invalid action accepted")

def test_observation():
    rgb=np.zeros((8, 10, 3), np.uint8)
    depth=np.ones((8, 10), np.float32)
    obs=dict(image=rgb, images={"wrist":rgb}, depth={"wrist":depth}, camera_info={"wrist":{"size":[10,8],"depth_size":[10,8],"depth_aligned_to_rgb":True}},
             q=np.zeros(6), dq=np.zeros(6), gripper_width=.04, q_image=np.zeros(6),
             image_age=0., time=0., motion_blocked=False)
    out=validate_observation(obs, ("wrist",))
    empty=dict(obs, image=None, images={}, depth={}, camera_info={}, q_image=None, image_age=None)
    validate_observation(empty, ("wrist",))
    assert not out["images"]["wrist"].flags.writeable
    assert not out["depth"]["wrist"].flags.writeable
    try: validate_observation(dict(obs, extra=1), ("wrist",))
    except ValueError: pass
    else: raise AssertionError("unknown observation field accepted")

if __name__ == "__main__":
    test_action(); test_observation(); print("control API OK")
