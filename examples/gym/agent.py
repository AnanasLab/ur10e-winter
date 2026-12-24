"""Hold the reset pose for one second of accepted 5 Hz steps, then finish."""
import sdk


def run(env):
    period = 1.0 / sdk.specification()["clock"]["observation_hz"]
    obs, _ = env.reset()
    hold = sdk.action(obs["q"], obs["gripper_width"])
    elapsed = 0.0
    while elapsed < 1.0 - 1e-9:
        before = obs["time"]
        obs, _, terminated, truncated, info = env.step(hold)
        if terminated or truncated:
            return
        # The environment paces step(). Never catch up with a double step.
        if info.get("accepted", True):
            elapsed += min(period, max(0.0, obs["time"] - before))
    env.step({"finish": True})
