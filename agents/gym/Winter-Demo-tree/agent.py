"""Winter demo. Request the observed pose for two seconds in Isaac Sim."""
def policy(obs):
    if obs["time"] >= 2.0:
        print("policy finished", flush=True)
        return {"finish": True}
    return obs["q"], obs["gripper_width"]
