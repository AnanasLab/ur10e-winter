"""Small closed-loop acceptance check in free space. No hardware drivers."""
import numpy as np

start = None

def policy(obs):
    global start
    if start is None:
        start = obs["q"].copy()
    if obs["motion_blocked"] or obs["gripper_width"] is None:
        raise RuntimeError("Missing feedback or blocked motion")
    assert obs["tick"] >= 0 and list(obs["frames"]) == list(obs["images"])
    if obs["images"]:
        primary = next(iter(obs["frames"].values()))
        assert abs(primary["capture"] + obs["image_age"] - obs["time"]) < 1e-6
        assert np.shape(primary["T_base_camera"]) == (4,4)
        assert obs["image"].dtype == np.uint8 and obs["q_image"].shape == (6,)
    # Wait for measured opening before asking for wrist motion.
    if abs(obs["gripper_width"] - .045) > .0015:
        return start, .045
    destination = start.copy()
    destination[5] += .02
    if max(abs(obs["q"] - destination)) < .001 and max(abs(obs["dq"])) < .002:
        return {"finish": True}
    return destination, .045

async def run(env):
    o = env.observe()
    q = o["q"].copy()
    jaw = await env.gripper.target(.045)
    if jaw["status"] != "succeeded":
        raise RuntimeError(str(jaw))
    q[5] += .02
    result = await env.arm.joint_target(q, duration=.8)
    if result["status"] != "succeeded":
        raise RuntimeError(str(result))
    o = env.observe()
    assert abs(o["gripper_width"]-.045)<.0015 and max(abs(o["q"]-q))<.002
