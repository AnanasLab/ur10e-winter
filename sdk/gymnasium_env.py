"""Optional Gymnasium adapter for local use. Core SDK uses the same reset/step API."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sdk import make,specification
from sorbonne_control.environment import POLICY_HZ


class WinterEnv(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':POLICY_HZ}

    def __init__(self,task='snowmen',*,render_mode='rgb_array',**kwargs):
        if render_mode not in (None,'rgb_array'):raise ValueError(render_mode)
        self.render_mode=render_mode
        self.session=make(task,**kwargs)
        cfg=specification()
        self.action_space=spaces.Dict({
            'q_target':spaces.Box(np.array(cfg['low']),np.array(cfg['high']),dtype=np.float64),
            'gripper_width':spaces.Box(0.,.14,shape=(),dtype=np.float64)})
        images={}
        depths={}
        for name in self.session.views:
            w,h=cfg['cameras'][name]['size']
            images[name]=spaces.Box(0,255,(h,w,3),np.uint8)
            depths[name]=spaces.Box(0.,np.inf,(h,w),np.float32)
        self.observation_space=spaces.Dict({
            'q':spaces.Box(-np.inf,np.inf,(6,),np.float64),
            'dq':spaces.Box(-np.inf,np.inf,(6,),np.float64),
            'gripper_width':spaces.Box(0.,np.inf,(),np.float64),
            'time':spaces.Box(0.,np.inf,(),np.float64),
            'motion_blocked':spaces.Discrete(2),
            'images':spaces.Dict(images), 'depth':spaces.Dict(depths)})

    def _convert(self,obs,info):
        data={k:obs[k] for k in self.observation_space.spaces}
        for k in ('gripper_width','time'):data[k]=np.asarray(data[k],dtype=np.float64)
        data['motion_blocked']=int(data['motion_blocked'])
        return data,dict(info,frames=obs['frames'],tick=obs['tick'])

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        return self._convert(*self.session.reset(seed=seed,options=options))

    def step(self,action):
        if isinstance(action,dict) and set(action)=={"q_target","gripper_width"}:
            action=(action["q_target"], action["gripper_width"])
        obs,r,term,trunc,info=self.session.step(action)
        data,info=self._convert(obs,info)
        return data,r,term,trunc,info

    def render(self):
        return self.session.render() if self.render_mode else None

    def close(self):
        self.session.close()
