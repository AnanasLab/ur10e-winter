from pathlib import Path
from sorbonne_control.isolated import Isolated
from sorbonne.paths import ROOT
from service.projects import LOCK
import numpy as np,json,sys,importlib.metadata as md

def binds():
    base=Path(__file__).resolve().parents[1]
    result=['--setenv','HOME','/tmp','--setenv','MUJOCO_GL','disable','--setenv','PYTHONDONTWRITEBYTECODE','1']
    def bind(src,dst):
        result.extend(['--ro-bind',str(src),dst])
    for key,v in LOCK.items():
        if md.version(key)!=v:raise RuntimeError('Runtime lock mismatch '+key)
    for name in ['mujoco','OpenGL','glfw','absl','etils','zipp','typing_extensions.py']:
        src=Path(np.__file__).parent.parent/name
        if src.exists():bind(src,'/packages/'+name)
    bind(base/'sdk/__init__.py','/public/sdk/__init__.py')
    bind(base/'sdk/spec.json','/public/sdk/spec.json')
    for item in ('base','hat','pompom','scarf','earmuffs'):
        bind(ROOT/'winter'/(item+'.npz'),'/public/winter/'+item+'.npz')
    bind(base/'planning/__init__.py','/public/planning/__init__.py')
    for file in ['model.py','paths.py','envelope.py','workspace.py','proximity.py','mj.py']:
        bind(ROOT/'sorbonne'/file,'/public/sorbonne/'+file)
    bind(base/'service/public.py','/public/sorbonne/__init__.py')
    for file in ['robot','scene','rig','extrinsics','stand','table','pieces']:
        bind(ROOT/'artifacts'/(file+'.json'),'/public/artifacts/'+file+'.json')
    for file in ['control.py','api.py','guard.so']:
        bind(base/'sorbonne_control'/file,'/public/sorbonne_control/'+file)
    return result

class Project(Isolated):
    def __init__(self,path,allow_finish=True,startup=30,*,log_path=None):
        self.startup_wait=startup
        super().__init__(path,allow_finish,startup,project=binds(),log_path=log_path)

    def infer(self, obs):
        # The synchronous simulator supplies one exposure for all views.
        # Preserve the individual timestamps on live and recorded frames.
        if "frames" not in obs:
            from rig import extrinsics, profile
            from sorbonne_control.control import DT
            cfg = profile()
            frames = {
                k: dict(K=cfg[k]["K"], T_base_camera=extrinsics(obs["q_image"], k),
                        capture=obs["time"] - obs["image_age"])
                for k in obs["images"]
            }
            obs = dict(obs, frames=frames, tick=round(obs["time"] / DT))
        self.last=obs
        if getattr(self,'archive',None):
            import time
            self.archive.put('observation',time.monotonic(),
                             {k:v for k,v in obs.items() if k not in ('image','images','depth')})
        reply=super().infer(obs)
        if getattr(self,'archive',None):
            self.archive.put('request',time.monotonic(),dict(obs_tick=obs['tick'],command=reply))
        return reply

    def terminal(self,obs,transition):
        # Wait for the worker to return from its last step, as for any other reply.
        if self.p.poll() is not None:return
        msg=dict(obs,_transition=transition)
        reply=self.pool.submit(self.infer,msg).result(timeout=self.startup_wait)
        if reply!={'finish':True}:raise RuntimeError('Expected end of Gym episode')

