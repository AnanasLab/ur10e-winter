"""One simulation owner. A replacement splices a validated brake and rest-to-rest path."""
from collections import deque
from copy import copy
from backends.stand.sweep import Envelope
import numpy as np
from sorbonne_control.control import DT,ACC,SPEED,BRAKE,decelerate,approach,target
from sorbonne_control.environment import plan, validate_path

class Motion:
    def __init__(self,env):
        self.e=env
        self.sweep=Envelope(env.controller.guard)
        self.fixed_jaw=False
        self.ids={}
        self.active={}
        self.paths=deque()
        self.jaw=None
    def finish(self,channel,state,reason=''):
        ident=self.active.pop(channel,None)
        if ident is not None:
            self.ids[ident].update(status=state,reason=reason,end=self.e.tick*DT)
        if channel=='arm':self.paths.clear()
        else:self.jaw=None
    def submit(self,cmd):
        key=cmd['id']
        if key in self.ids:return self.ids[key]
        now=self.e.tick*DT
        result=self.ids[key]=dict(id=key,status='rejected',start=now,reason='')
        c=self.e.controller
        try:
            channel=cmd['channel']
            if channel not in ['arm','gripper']:raise ValueError('channel')
            if cmd.get('deadline') is not None and not now<=float(cmd['deadline']):raise ValueError('stale')
            prev=self.active.get(channel)
            if prev!=cmd.get('replace'):raise ValueError('conflict or stale handle')
            if channel=='arm':
                points = validate_path(cmd['q'],cmd['t'],cmd.get('expected_start'),c.x[:6])
                start=c.x.copy()
                v=c.v.copy()
                prefix=deque()
                while np.any(v[:6]):
                    v=decelerate(v)
                    if c.braking_path(start,v):raise ValueError('brake')
                    prefix.append(v[:6].copy())
                    start+=v*DT
                # Use the same independent finger sweep as the stand planner.
                proxy=copy(c)
                proxy.x,proxy.v=start.copy(),np.zeros(7)
                proxy.guard=self.sweep
                path=self.sweep.plan_arm(lambda: plan(proxy,points,hold_jaw=True))
                fixed=self.sweep.interval is None
                if fixed and ('gripper' in self.active or c.v[6]):
                    raise ValueError('Trajectory needs the original fixed jaw')
                self.fixed_jaw=fixed
                prefix.extend(u[:6].copy() for u in path)
                if prev:self.finish(channel,'superseded')
                self.paths=prefix
                result.update(ticks=len(prefix),progress=0.)
            else:
                if 'arm' in self.active and self.fixed_jaw:
                    raise ValueError('No verified clearance for concurrent jaw motion')
                goal=target(c.x[:6],cmd['width'])
                if 'arm' not in self.active:
                    issue=c.guard.path(c.x,goal)
                    if issue:raise ValueError(issue)
                jaw=goal[6]
                if prev:self.finish(channel,'superseded')
                self.jaw=jaw
            self.active[channel]=key
            result['status']='running'
        except (ValueError,TypeError,KeyError,OverflowError) as err:
            result.update(reason=str(err))
        return result.copy()
    def cancel(self,key):
        for channel,i in self.active.items():
            if key==i:
                self.ids[i]['status']='canceling'
                if channel=='arm':self.paths.clear()
                else:self.jaw=None
                return True
        return False
    def step(self):
        e=self.e;c=e.controller
        u=decelerate(c.v)
        if self.paths:u[:6]=self.paths.popleft()
        if self.jaw is not None:
            speed=approach(np.array([self.jaw-c.x[6]]),SPEED[6],BRAKE[6])[0]
            u[6]=c.v[6]+np.clip(speed-c.v[6],-DT*ACC[6],DT*ACC[6])
        # Each simultaneous pair is checked again by Env.advance including
        # speed-independent geometric braking and the jaw contact latch.
        if not c.guard.speed_ok(c.x,u) or np.any(abs(u-c.v)>ACC*DT+1e-8):
            for channel in list(self.active):self.finish(channel,'failed','dynamics')
            u=decelerate(c.v)
        if e.scene.pinched and u[6]>0:
            self.finish('gripper','succeeded','contact')
            u[6]=0.
        e.path.append(u)
        e.advance()
        if c.why:
            for channel in list(self.active):self.finish(channel,'failed',c.why)
        for channel,i in list(self.active.items()):
            r=self.ids[i]
            rest=not np.any(c.v[:6]) if channel=='arm' else c.v[6]==0
            if r['status']=='canceling':
                if rest:self.finish(channel,'canceled')
            elif channel=='arm':
                r['progress']=1-len(self.paths)/r['ticks']
                if not self.paths and rest:self.finish(channel,'succeeded')
            elif rest and (e.scene.pinched or abs(self.jaw-c.x[6])<1e-8):
                self.finish(channel,'succeeded','contact' if e.scene.pinched else '')
