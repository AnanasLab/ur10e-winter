def policy(obs):
    return obs["q"], min(0.14, obs["gripper_width"])
