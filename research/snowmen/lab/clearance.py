"""Recreate both recorded wrist sweep failures; check all previous seats after retreat."""
from vis import *
from bench import Lab, Env, R, prop, size
from plan import Planner, closed
from agent import Builder
from arm import times, poses

def cases():
 for key,points,x in [('c/22/17',[[323.4,-90.7],[-140.1,170.1],[-229.6,-97.6]],-413),('c/20/11',[[-400.3,-97.3],[187.8,89.5]],2)]:
    cams,lab=load(key); b=Builder(None);b.towers=list(np.asarray(points));ps=b.scan(cams);p=min(ps,key=lambda p:abs(p.xy[0]-x));m=b.plan(p,ps,b.towers);print(key,m)
    if m is None:continue
    specs=[];protected=[]
    for i,(f,c,r) in enumerate(lab):
        a=c-HEIGHT[f]*r[:,2];name=('base','body','head')[i%3]+str(i//3)
        z=size[f];specs.append(prop(name,f,a*.001,np.array(z[:3])*.001,z[3]*.001,R.from_matrix(r)))
        if min(np.linalg.norm(a[:2]-xy) for xy in points)<5:protected.append(i)
    yield key,m,specs,protected

def verify(l,specs,m,protected):
 l.start(specs);l.pause(.36)
 initial=[l.get(i)[0] for i in protected];q=m.q;w=m.w
 def traj(i,j):l.send('arm',q=q[i:j],t=times(q[i-1:j]))
 l.jaw(w+19);traj(1,4);l.jaw(closed(m.p,w));print('gap',l.e.observe()['gripper_width']*1000);traj(4,9);l.jaw(w+19);traj(9,12);l.pause(2.)
 shifts=[np.linalg.norm(l.get(i)[0]-a) for i,a in zip(protected,initial)]
 print('protected',len(protected),'shifts mm',np.round(shifts,2),'max tilt',round(max(np.arccos(np.clip(l.get(i)[1][2,2],-1,1))/DEG for i in protected),2))

scenes=list(cases())
if len(sys.argv)>1:
 with Env(engine='isaac',quality='off') as e:
    lab=Lab(e)
    for key,m,sp,protect in scenes:print(key);verify(lab,sp,m,protect)
