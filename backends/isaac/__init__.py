from threading import Thread,Condition
from queue import SimpleQueue,Empty
import time,copy
import numpy as np
from runtime.motion import Motion
from sorbonne_control import Env
from sorbonne_control.control import DT
from scenarios import make
from rig import profile,extrinsics

class Local:
    def __init__(self,task='snowmen',seed=0,limit=420,**kwargs):
        self.stop_requested=False
        self.commands=SimpleQueue()
        self.lock=Condition()
        self.latest=None
        self.done=False
        self.error=None
        self.limit=limit
        self.task=make(task,seed)
        self.kwargs=kwargs
        self.thread=Thread(target=self.loop,daemon=True)
        self.thread.start()
        with self.lock:
            self.lock.wait_for(lambda:self.latest is not None or self.done)
        if self.error:raise self.error
    def loop(self):
        try:
            with Env(**self.kwargs) as e:
                self.task.limit_s=self.limit
                e.reset(self.task.props())
                self.task.attach(e)
                m=Motion(e)
                profile_data=profile()
                start=time.monotonic()
                stamp=None;meta={}
                while e.tick*DT<self.limit and not self.stop_requested and not self.task.terminal:
                    for _ in range(32):
                        try:cmd=self.commands.get_nowait()
                        except Empty:break
                        if 'cancel' in cmd:m.cancel(cmd['cancel'])
                        else:m.submit(cmd)
                    obs=e.observe()
                    if e.latest and stamp!=e.latest[0]:
                        stamp=e.latest[0]
                        meta={k:dict(K=profile_data[k]['K'],T_base_camera=extrinsics(obs['q_image'],k),capture=stamp*DT) for k in obs['images']}
                    obs.update(frames=meta,tick=e.tick)
                    with self.lock:
                        self.latest=obs
                        self.status={k:v.copy() for k,v in m.ids.items()}
                        self.lock.notify_all()
                    m.step()
                    delay=start+e.tick*DT-time.monotonic()
                    if delay>0:time.sleep(delay)
                for k in list(m.active):m.finish(k,'canceled','episode ended')
                self.status=m.ids
                self.result=self.task.finish(e,'time_limit' if e.tick*DT>=self.limit else 'finished')
        except BaseException as ex:self.error=ex
        finally:
            with self.lock:self.done=True;self.lock.notify_all()
    def call(self,op,**args):
        with self.lock:
            if self.error:raise self.error
            if op=='status':
                default={'status':'canceled','reason':'episode ended'} if self.done else {'status':'pending'}
                return self.status.get(args['id'],default).copy()
            if self.done:raise RuntimeError('episode finished')
            if op=='observe':
                after=args.get('after',-1)
                if not self.lock.wait_for(lambda:self.done or self.latest['tick']>after,args.get('timeout',5)):raise TimeoutError()
                if self.done:raise RuntimeError('episode finished')
                d=self.latest
                return {k:(dict(v) if k=='images' else copy.deepcopy(v) if k!='image' else v) for k,v in d.items()}
            if op=='send':self.commands.put(copy.deepcopy(args));return True
            raise ValueError(op)
    def close(self):
        self.stop_requested=True;self.thread.join()
        if self.error:raise self.error
        return self.result
