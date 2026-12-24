"""Run the same policy with SDK commands, rendering only while observing, for development."""
import sys,os,time,pathlib,asyncio,json
S=pathlib.Path(os.environ['S']);sys.path.insert(0,str(S/'project'))
import numpy as np
from rig import extrinsics,profile
from sorbonne_control import Env
from sorbonne.model import table_pose
from scenarios import make
from runtime.motion import Motion
from sdk import Session
from PIL import Image
import agent
rig=profile(); inv=np.linalg.inv(table_pose());np.set_printoptions(precision=2,suppress=True)

class Client:
 def __init__(self,e,t,folder):
    self.e=e;e.scene.monitor=None;e.capture_enabled=False;e.reset(t.props());t.attach(e)
    self.folder=folder;folder.mkdir(parents=True,exist_ok=True)
    self.m=Motion(e);self.ids=self.m.ids;self.t=t;self.start=time.monotonic();self.idx=0
 def log(self):
    poses=np.array([inv@self.e.scene.truth['objects'][s['name']]['pose'] for s in self.t.specs]);poses[:,:3,3]*=1000
    print('debug %5.2f %5.2f'%(self.e.tick*.008,time.monotonic()-self.start),np.c_[poses[:,:3,3],np.arccos(poses[:,2,2].clip(-1,1))*180/np.pi].round(1).ravel().tolist() if False else ' | '.join('%s %.1f,%.1f,%.1f:t%.0f'%(s['name'][:1]+s['name'][-1],*p[:3,3],np.arccos(p[2,2].clip(-1,1))*180/np.pi) for s,p in zip(self.t.specs,poses)))
    return poses
 def call(self,op,**kw):
    e=self.e
    if e.tick>52500:raise agent.Stop('time')
    if op=='send':
        self.m.submit(kw);cmd=self.ids[kw['id']]
        while cmd['status']=='running' and e.tick<52500:self.m.step()
        if cmd['status']!='succeeded':print('debug reject',cmd)
        if kw.get('channel')=='gripper' or len(kw.get('q',[]))==5:self.log()
        return True
    if op=='status':return self.ids[kw['id']]
    if 'after' in kw:
        if e.tick==0:e.advance(201)
        e.capture_enabled=True;e.advance(49);e.capture_enabled=False
    o=e.observe();o.update(frames={k:dict(K=rig[k]['K'],T_base_camera=extrinsics(o['q_image'],k),capture=e.latest[0]*.008) for k in o['images']},tick=e.tick)
    if 'after' in kw:
        path=self.folder/str(self.idx);path.mkdir(exist_ok=True);p=self.log();p[:,:3,3]*=.001
        np.savez(path/'label.npz',p=p,forms=[s['form'] for s in self.t.specs])
        for k,rgb in o['images'].items():Image.fromarray(rgb).save(path/(k+'.png'),compress_level=1)
        np.savez(path/'obs.npz',q=o['q_image'],**{k:inv@extrinsics(o['q_image'],k) for k in o['images']},**{'K'+k:rig[k]['K'] for k in o['images']}); self.idx+=1
    return o

if __name__=='__main__':
 with Env(engine='isaac',camera_hz=5) as e:
    for i in map(int,sys.argv[2:]):
        t=make('snowmen',i);print('SCENE',i,[s['form'] for s in t.specs]);client=Client(e,t,S/'runs'/sys.argv[1]/str(i))
        try:asyncio.run(agent.run(Session(client)))
        except Exception as ex:
            import traceback;traceback.print_exc()
        client.log();report=t.finish(e);print('RESULT',report)
        (client.folder/'result.json').write_text(json.dumps(report,indent=2))
