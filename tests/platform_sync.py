from pathlib import Path
import sys
import numpy as np
import sdk

if __name__ == "__main__":
    with sdk.make("snowmen", engine="mujoco", quality="off", views=[], limit=0.1) as env:
        obs, info = env.reset(seed=4)
        assert info["task"] == "snowmen"
        assert obs["images"] == {} and obs["depth"] == {}
        next_obs, reward, terminated, truncated, info = env.step(
            sdk.Action(obs["q"], obs["gripper_width"])
        )
        assert next_obs["time"] > obs["time"]
        assert not terminated and truncated
        print("synchronous API OK")
