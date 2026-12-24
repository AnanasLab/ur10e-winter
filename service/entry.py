"""Participant process. The transport carries only public observations and actions."""
import sys,resource,json,runpy
from pathlib import Path
src,dst=sys.stdin.buffer,sys.stdout.buffer
sys.stdout=sys.stderr
sys.path[:0]=['/packages','/public','/project']
resource.setrlimit(resource.RLIMIT_AS,(3<<30,3<<30))
resource.setrlimit(resource.RLIMIT_CPU,(600,605))
resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
import numpy as np
from sorbonne_control.api import Action

def send(obj):
    dst.write(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False).encode()+b'\n')
    dst.flush()

def recv():
    d=json.loads(src.readline())
    if 'sizes' in d:
        for k in ('q','dq','q_image'):
            if d.get(k) is not None:d[k]=np.asarray(d[k],float)
        for frame in d['frames'].values():
            for key in ('K','D','q_image','T_base_camera'):
                if frame.get(key) is not None:frame[key]=np.asarray(frame[key])
        d['images']={k:np.frombuffer(src.read(int(np.prod(shape))),dtype=np.uint8).reshape(shape) for k,shape in d.pop('sizes').items()}
        d['image']=next(iter(d['images'].values()),None)
        if 'depth_sizes' in d:
            d['depth'] = {}
            for name, shape in d.pop('depth_sizes').items():
                pixels = int(np.prod(shape))
                d['depth'][name] = np.frombuffer(src.read(pixels * 4), dtype=np.float32).reshape(shape)
    return d

def reply(out):
    if isinstance(out, Action):
        out = {"finish": True} if out.finish else (out.q_target, out.gripper_width)
    if isinstance(out,dict):
        send(out)
    else:
        q,w=out
        send(dict(q_target=np.asarray(q,float).tolist(),gripper_width=float(w)))

class Episode:
    """A submission owns one episode. reset does not command a physical reset."""
    started=done=False
    def reset(self,*,seed=None,options=None):
        if self.started or seed is not None or options:raise RuntimeError('One organizer-supplied episode')
        self.started=True
        self.obs=recv()
        return self.obs,{'task':meta['task']}
    def step(self,action):
        if not self.started or self.done:raise RuntimeError('No active episode')
        reply(action)
        self.obs=recv()
        reward,term,trunc,info=self.obs.pop('_transition',(0.,False,False,{}))
        self.done=term or trunc
        return self.obs,reward,term,trunc,info
    def render(self):return self.obs['image']
    def close(self):self.done=True

try:
    meta=json.loads(Path('/project/winter.json').read_text())
    path,entry=meta['entry'].split(':')
    path=Path('/project')/path
    sys.path.insert(0,str(path.parent))
    fn=runpy.run_path(str(path))[entry]
    send({'ready':True})
    if meta['mode']=='gym':
        session=Episode()
        fn(session)
        # A normal return finishes the episode. Allow the host to deliver a
        # terminal observation or discard a late return without closing IPC.
        while True:
            send({'finish':True})
            if not src.peek(1):break
            recv()
    else:
        while True:reply(fn(recv()))
except BaseException as e:send(dict(error=(type(e).__name__+': '+str(e))[:400]))
