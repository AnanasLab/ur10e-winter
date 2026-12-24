"""Generate calibrated home views, verification trace and inspection-angle RTX frames."""
from sorbonne_control import Env
from sorbonne.lead import *
from sorbonne_control.control import *
from sorbonne_control.tasks import make
from sorbonne.model import *
from sorbonne.kit import Kit
from PIL import Image
import sys
out=Path('demo');out.mkdir(exist_ok=True)
def record():
 with Env() as e:
    task=make('snowmen',0)
    obs=e.reset(task.props())
    for name,p in obs['images'].items(): Image.fromarray(p).save(out/(name+'.png'))
    print('home',obs['q'],flush=True)
    e.capture_enabled=False
    q=[]; cable=[];time=[]; err=[];gap=[]; length=[]
    def tick(e):
        m=e.scene.truth['lead']; w=knots(m); pins=ends(e.controller.frames)
        err.append(np.linalg.norm(w[[0,-1]]-pins,axis=1).max())
        gap.append(np.linalg.norm(m[1:,:3,3]-m[:-1,:3,3]-(m[1:,:3,0]+m[:-1,:3,0])*(STEP/2),axis=1).max())
        length.append(np.linalg.norm(np.diff(w,axis=0),axis=1).sum())
        if e.tick % 5 == 0:
            time.append(e.tick*.008);q.append(e.controller.x.copy()); cable.append(w)
    e.on_tick=tick
    tick(e);e.advance(100)
    for a,width in [([8,9,-8,-24,-23,-58],.065),([-9,-5,4,-33,2,58],.035),([0,9,-12,-6,-37,82],.08),([0,0,0,0,0,0],0)]:
        e.set_target(HOME[:6]+np.deg2rad(a),width)
        for k in range(650):
            e.advance()
            if np.linalg.norm(e.controller.x-e.goal)<1e-6 and not np.any(e.controller.v):break
        print('target',a,k,e.controller.why,e.blocked,flush=True)
        assert k<649 and not e.blocked
        e.advance(58)
    e.advance(75)
    print(max(err),max(gap),min(length),max(length),flush=True)
    np.savez_compressed(out/'trace.npz',q=q,lead=cable,time=time,pin=err,gap=gap,length=length)
def look(pos,dst):
 z=np.array(dst)-pos;z=z/np.linalg.norm(z)
 x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x)
 h=I.copy();h[:3,:3]=np.column_stack([x,np.cross(z,x),z]);h[:3,3]=pos
 return h
def render(preview):
 cfg=Config(engine='isaac',quality='rtx-now',cameras=('shoulder_down',),led=False)
 k=Kit(cfg,render=True,low_latency=True)
 try:
    key='shoulder_down'; rig=deepcopy(RIG)
    rig[key].update(size=[1600,900],K=[[1095,0,799.5],[0,1095,449.5],[0,0,1]],near=.15)
    k.call('visual',{},'rtx-now',False,rig)
    d=np.load(out/'trace.npz')
    indices=range(0,len(d['q']),40 if preview else 1)
    for i in indices:
        links=poses(d['q'][i]); pts=d['lead'][i];links['_lead']=pts
        center=.5*(pts[0]+pts[-1]);center[2]-=.075
        offset=np.array([-.50,-.49,.10])
        camera=look(center+offset,center)
        ims,_=k.call('gfx_capture',links,{key:camera},{})
        Image.fromarray(ims[key][:,:,:3]).save(out/('f%04d.jpg'%i),quality=96)
        if i%40==0:print('frame',i,flush=True)
 finally:k.close()
if __name__=='__main__':
 if 'record' in sys.argv:record()
 if 'render' in sys.argv:render('preview' in sys.argv)
