"""Clocked simulator. One owner advances physics while the client computes."""
from threading import Thread,Condition
from pathlib import Path
import time,copy
import numpy as np
from sorbonne.model import gap
from sorbonne_control import Env
from sorbonne_control.control import DT,target
from sorbonne_control.environment import DEADLINE_S, next_policy_tick, ticks
from scenarios import make
from rig import profile,extrinsics
from .archive import Archive
from sorbonne_control.api import action as normalize_action

class Simulation:
    def __init__(self,task='snowmen',*,limit=420.,views=None,engine='isaac',
                 recording=None,quality='rtx-speed',**options):
        if not 0 < limit <= 420 or not np.isfinite(limit):raise ValueError("limit")
        self.task,self.limit=task,limit
        self.recording=Path(recording) if recording else None
        self.n=0
        self.cameras=profile()
        self.views=list(self.cameras if views is None else views) if quality!='off' else []
        self.options=dict(engine=engine,views=self.views,quality=quality if self.views else 'off',
                          **options)
        # MuJoCo EGL contexts are thread-affine. Keep capture on the owner
        # thread there, while Isaac may use the asynchronous capture worker.
        self.options.setdefault('asynchronous_camera', engine != 'mujoco')
        self.thread=None
        self.env=None
        self.condition=Condition()
    def _join(self):
        if self.thread is not None:
            with self.condition:
                self.stopping=True
                self.condition.notify_all()
            self.thread.join()
            self.thread=None
            if self.error: raise self.error
    def reset(self,*,seed=None,options=None):
        self._join()
        if seed is None:seed=int(np.random.default_rng().integers(2**31))
        self.game=make(self.task,seed,**(options or {}))
        self.game.limit_s=self.limit
        self.error=self.result=self.obs=self.request=self.log=None
        self.done=self.stopping=False
        self.status='finished'
        self.seq=self.ack=self.late=0
        self.info={}
        self.n+=1
        self.thread=Thread(target=self._run,daemon=True)
        self.thread.start()
        with self.condition:
            self.condition.wait_for(lambda:self.obs is not None or self.done)
            if self.error:raise self.error
            return self._read(),{'task':self.task}
    def _read(self):
        self.issued=time.monotonic()
        return {k:dict(v) if k in ('images','depth') else v if k=='image' else copy.deepcopy(v) for k,v in self.obs.items()}
    def step(self,action):
        with self.condition:
            if self.thread is None:raise RuntimeError('reset required')
            if self.error:raise self.error
            if getattr(self,'delivered',False):raise RuntimeError('episode finished')
            if not self.done:
                command=normalize_action(action)
                finish=command.finish
                if not finish:
                    target(command.q_target, command.gripper_width)
                    action=dict(q_target=np.array(command.q_target,copy=True),
                                 gripper_width=float(command.gripper_width))
                else:
                    action={"finish": True}
                self.seq+=1
                self.request=(self.seq,action,time.monotonic()-self.issued)
                self.condition.wait_for(lambda:self.ack>=self.seq or self.done)
            if self.error:raise self.error
            truncated=self.done and self.result['status']=='time_limit'
            self.delivered=self.done
            info=dict(self.info)
            if self.done:info.update(self.result)
            return self._read(),float(info.get('score',0)),self.done and not truncated,truncated,info
    def render(self):
        if self.obs is None:raise RuntimeError('reset required')
        return self.obs['image']
    def _view(self,e):
        obs=e.observe()
        obs['tick']=e.tick
        obs['frames']={}
        if e.latest:
            stamp=e.latest[0]
            for k in obs['images']:
                obs['frames'][k]=dict(K=self.cameras[k]['K'],D=self.cameras[k]['D'],
                         seq=stamp,capture=stamp*DT,age=obs['image_age'],q_image=obs['q_image'],
                         T_base_camera=extrinsics(obs['q_image'],k))
        return obs
    def _frame(self,stamp,q,rgb):
        if 0<=stamp<self.count_until:self.captures+=1
        if self.log:
            for k,p in rgb.items():
                self.log.put(k,stamp*DT,dict(seq=stamp,q_image=q,T_base_camera=extrinsics(q,k)),p)
    def _state(self,e):
        if self.log:
            c=e.controller
            self.log.put('state',e.tick*DT,dict(q=c.x[:6].copy(),v=c.v[:6].copy(),
                gripper_width=gap(c.frames),blocked=e.blocked,why=c.why))
    def _publish(self,e,seq):
        obs=self._view(e)
        if obs['image_age'] is not None:self.ages.append(obs['image_age'])
        if self.log:self.log.put('observation',e.tick*DT,
                {k:v for k,v in obs.items() if k not in ('image','images','depth')})
        with self.condition:
            self.obs=obs
            self.ack=seq
            self.condition.notify_all()
    def _run(self):
        try:
            self.delivered=False
            self.ages=[]
            self.captures=0
            self.count_until=ticks(self.limit)
            if self.env is None:self.env=Env(**self.options)
            e=self.env
            if self.recording:
                self.log=Archive(self.recording/('%04d.sqlite'%self.n),self.cameras)
                self.log.put('episode',0,dict(task=self.task,seed=self.game.seed,limit=self.limit))
            e.on_tick,e.on_frame=self._state,self._frame
            e.reset(self.game.props())
            self.game.attach(e)
            self._state(e)
            self._publish(e,0)
            start=time.monotonic()
            next_tick=0
            pending=None
            while e.tick<ticks(self.limit) and not self.game.terminal:
                with self.condition:
                    if self.stopping:break
                    cmd=self.request
                    self.request=None
                if cmd is not None:
                    seq,action,delay=cmd
                    late=delay>DEADLINE_S
                    self.late+=int(late)
                    self.info=dict(accepted=not late,latency=delay,motion_blocked=e.blocked,
                                   reason='late' if late else e.controller.why)
                    if self.log:
                        self.log.put('action',e.tick*DT,dict(command=action,obs_tick=self.obs['tick'],
                           frames={k:v['capture'] for k,v in self.obs['frames'].items()},**self.info))
                    if not late:
                        if action.get('finish'):break
                        e.set_target(**action)
                    e.blocked=False
                    pending=seq
                    next_tick=next_policy_tick(e.tick, e.policy_hz)
                e.advance()
                delay=start+e.tick*DT-time.monotonic()
                if delay>0:time.sleep(delay)
                if pending and e.tick>=next_tick and e.tick<ticks(self.limit) and not self.game.terminal:
                    self._publish(e,pending)
                    pending=None
            elapsed=time.monotonic()-start
            stop=self.count_until=e.tick
            if stop>=ticks(self.limit):self.status='time_limit'
            result=self.game.finish(e,self.status)
            e._flush_frame()
            count=self.captures
            self.obs=self._view(e)
            if self.log:self.log.put('terminal',e.tick*DT,
                        {k:v for k,v in self.obs.items() if k not in ('image','images','depth')})
            result.update(seed=self.game.seed,diagnostics=dict(wall_s=elapsed,rtf=stop*DT/elapsed,
                frames=count,frames_per_second=count/elapsed,decisions=self.seq,
                age_p95_s=float(np.percentile(self.ages,95)) if self.ages else None,missed_deadlines=self.late))
            self.result=result
            if self.log:self.log.put('result',e.tick*DT,result)
        except BaseException as error:self.error=error
        finally:
            try:
                if self.log:self.log.close()
            except BaseException as error:self.error=error
            # Release EGL on the thread that owns the context before it exits.
            if self.options['engine']=='mujoco' and self.views and self.env is not None:
                try:self.env.close()
                except BaseException as error:
                    if self.error is None:self.error=error
                finally:self.env=None
            with self.condition:
                self.done=True
                self.condition.notify_all()
    def close(self):
        try:self._join()
        finally:
            if self.env:self.env.close()
            self.env=None
        return self.result
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
