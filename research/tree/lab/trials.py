"""Development only. Isaac/PhysX, Winter motion and scoring. Drop unused video during moves."""
from sorbonne_control.gifts import TREE_SCORE_RADIUS
assert TREE_SCORE_RADIUS == .15
from data import *
import asyncio,time,os
from sorbonne_control import Env
from sdk import Session
class LocalTest(Session):
 async def next_observation(self,after,timeout=5):return self.client.call('observe',after=after,timeout=timeout)
from runtime.motion import Motion
from scenarios import make
from rig import profile,extrinsics
from sorbonne_control.control import DT
from agent import run
from motion import INV

def mm(v):return (np.array(v)*1000).round().astype(int).tolist()
class Test:
 def __init__(self,e):self.e=e;self.cfg=profile()
 def call(self,op,**args):
    m=self.m;e=self.e
    if op=='status':return m.ids[args['id']].copy()
    if op=='send':
        if 'cancel' in args:raise ValueError(args)
        n=e.tick
        e.capture_enabled=False
        r=m.submit(args)
        while m.active and not self.task.terminal:m.step()
        r=m.ids[args['id']]
        if self.task.terminal:raise KeyboardInterrupt
        if r['status']!='succeeded':print('FAIL',r,flush=True)
        e.capture_enabled=True
        if e.tick-n>90:
            self.show();self.snap+=1
            print('EVENTS',[(a,list(x))for a,x in e.contact_events if a>=n and 'tree' in x and not 'working_surface' in x][:5],flush=True)
        return True
    if op=='observe':
        if args.get('after',-1)>=e.tick:
            for i in range(10):
                self.m.step()
                if self.task.terminal:raise KeyboardInterrupt
        o=e.observe();o.update(tick=e.tick,frames={k:dict(K=self.cfg[k]['K'],T_base_camera=extrinsics(o['q_image'],k),capture=o['time']-o['image_age']) for k in o['images']})
        if self.save and o['image_age']<.35 and np.max(np.abs(o['q_image']-o['q']))<.0001:
            if self.snap not in self.saved:
                self.saved.add(self.snap);self.save.mkdir(exist_ok=True,parents=True)
                with open(self.save/f'{self.snap}.pkl','wb') as f:pickle.dump(dict(obs=o,eval=self.states()),f)
        return o
    raise Exception(op)
 def states(self):
    return [(s['form'],s['size'],INV@self.e.scene.truth['objects'][s['name']]['pose']) for s in self.task.props()]
 def show(self):
    states=self.states();pts=np.array([v[:2,3]for k,s,v in states]);rad=np.linalg.norm(pts[:-1]-pts[-1],axis=1);print('REAL',round(self.e.tick*DT,1),round(np.rad2deg(self.task.max_tilt),2),mm(rad),mm(pts),flush=True)
 def trial(self,seed):
    start=time.time();self.task=make('tree',seed);self.m=Motion(self.e);self.snap=0;self.saved=set();self.save=T/'tests'/os.environ['SAVE']/str(seed) if os.environ.get('SAVE') else None
    self.e.reset(self.task.props());self.task.attach(self.e)
    print('SEED',seed,' '.join(k for k,s,v in self.states()),flush=True);self.show()
    try:asyncio.run(run(LocalTest(self)))
    except KeyboardInterrupt:
        if not self.task.terminal:raise
    r=self.task.finish(self.e);self.show()
    print('RESULT',seed,r['score'],r['status'],round(r['max_tree_tilt_deg'],2),r['counted'],'sim',round(r['stop_tick']*.008,2),'real',round(time.time()-start,1),flush=True)

with Env(engine='isaac',views=('wrist','left','right')) as e:
    test=Test(e)
    for i in sys.argv[1:]:test.trial(int(i))
