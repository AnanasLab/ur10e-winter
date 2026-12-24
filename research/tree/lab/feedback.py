"""Logic tests on frozen Isaac observations. No motion backend. Faults are injected, not real incidents."""
from pathlib import Path
import asyncio,pickle
import numpy as np
import agent

root=Path(__file__).resolve().parents[1]
# Reset and an actual left survey pose from the same development trial.
def frame(n):
    with open(root/'tests'/ 'batch10'/'125'/f'{n}.pkl','rb') as f:return pickle.load(f)['obs']
reset,survey=frame(0),frame(1)

class Record:
    def __init__(self,test):
        self.arm=self.gripper=self
        self.test=test;self.opened=False;self.scanned=False
        self.at=0.;self.requests=[];self.reads=0
    def observe(self):
        ref=survey if self.scanned else reset
        obs=dict(ref, time=self.at, tick=round(self.at/.008))
        obs['frames']={k:dict(fr,capture=self.at-.128) for k,fr in ref['frames'].items()}
        if self.opened:obs['gripper_width']=agent.WIDTH
        if self.test=='start':obs['q']=obs['q']+.01
        if self.scanned:
            if self.test=='blocked':obs['motion_blocked']=True
            if self.test=='dq':obs['dq']=np.full(6,.008)
            if self.test=='width':obs['gripper_width']=None
            if self.test=='pose':obs['q_image']=ref['q']+.006
            if self.test=='old' or (self.test=='slow' and self.reads<6):
                obs['frames']['right']['capture']=self.at-.6
        return obs
    async def next_observation(self,after):
        self.at+=.080
        if self.scanned:self.reads+=1
        return self.observe()
    async def target(self,width,deadline):
        self.requests.append('jaw');self.opened=True;self.at+=.56
        return dict(status='succeeded')
    async def follow_trajectory(self,t,q,expected_start,deadline):
        assert deadline>self.at and np.abs(self.observe()['q']-expected_start).max()<.002
        if not self.scanned:
            assert np.abs(q[-1]-survey['q']).max()<.002
            self.requests.append('scan');self.scanned=True;self.at+=t[-1]
            return dict(status='succeeded')
        if self.test=='slow':assert self.reads>=6
        self.requests.append('proposal')
        if self.test in ('stale','stale start'):return dict(status='rejected',reason=self.test)
        if self.test=='aborted':return dict(status='canceled',reason='episode ended')
        return dict(status='rejected',reason='geometry')

async def test():
    print('Offline logic test: Isaac RGB + joint samples, injected faults; no actuator or simulator commands.')
    for key,n in [('start',-1),('old',0),('width',0),('dq',0),('blocked',0),('pose',0),('slow',1),('rejected',1),('aborted',1),('stale',2),('stale start',2)]:
        client=Record(key)
        await agent.run(client)
        expected=[] if n<0 else ['jaw','scan']+['proposal']*n
        assert client.requests==expected,(key,client.requests,expected)
        print('OK',key,'requests',client.requests,'frames_after_scan',client.reads,flush=True)
    print('PASS 11/11')
if __name__=='__main__':asyncio.run(test())
