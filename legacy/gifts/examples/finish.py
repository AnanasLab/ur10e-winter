def policy(obs):
    if obs["time"] >= 0.12:
        return {"finish": True}
    return obs["q"], 0.09
