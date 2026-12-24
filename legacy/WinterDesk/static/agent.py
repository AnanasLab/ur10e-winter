"""Gym example. Hold the current pose, then finish the episode."""
import sdk

def run(env):
    observation,info=env.reset()
    config=sdk.specification()
    assert len(config['joints'])==6
    vertices,faces=sdk.snow_mesh('hat')
    assert vertices.shape[1]==faces.shape[1]==3
    while True:
        action=sdk.action(observation['q'], observation['gripper_width'])
        observation,reward,terminated,truncated,info=env.step(action)
        if terminated or truncated:return
        if observation['time']>=2:return
