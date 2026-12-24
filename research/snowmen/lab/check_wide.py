"""Reconstruct problem episodes from Isaac recordings. Compare wide-tilt regrasp poses in physics."""
import os,sys,pathlib
S=pathlib.Path(os.environ['S']); sys.path.insert(0,str(S/'versions/wide'))
import arm,plan,vision,agent
from vis import load
from bench import Lab,Env,make,np,R,prop,size
from check_transfer import play

def replay(l,key,retry):
 cams,lab=load(key)
 b=agent.Builder(None);b.towers=[c[:2] for f,c,r in lab if f=='base' and r[2,2]>.99 and any(ff=='scarf' and cc[2]>57 and np.linalg.norm(cc[:2]-c[:2])<5 and rr[2,2]>.99 for ff,cc,rr in lab)]
 ps=b.scan(cams); heads=[p for p in ps if p.f=='pompom' and p.theta>104]
 if not heads:print('no head',key);return
 p=heads[0];p.retry=retry;m=b.plan(p,ps,b.towers)
 print('plan',key,retry,m,flush=True)
 if not m: return
 specs=[];protected=[];idx=None
 for i,(f,c,r) in enumerate(lab):
    a=c-vision.HEIGHT[f]*r[:,2];name=('base','body','head')[i%3]+str(i//3)
    z=size[f];specs.append(prop(name,f,a*.001,np.array(z[:3])*.001,z[3]*.001,R.from_matrix(r)))
    if any(np.linalg.norm(a[:2]-xy)<5 for xy in b.towers):protected.append(i)
    if np.linalg.norm(c[:2]-p.xy)<10:idx=i
 assert idx is not None
 l.start(specs);l.pause(.36)
 initial=[l.get(i)[0] for i in protected];init,rot=l.get(idx)
 try:gap=play(l,m)
 except Exception as ex:print('error',key,str(ex)[:180]);return
 c,r=l.get(idx);shifts=[np.linalg.norm(l.get(i)[0]-a) for i,a in zip(protected,initial)]
 angle=lambda a:round(np.arccos(a[2,2].clip(-1,1))/arm.DEG,2)
 print('end',key,retry,'gap',round(gap,2),'from',angle(rot),'to',angle(r),'XY error mm',round(np.linalg.norm((c+vision.HEIGHT[p.f]*r[:,2])[:2]-m.goal[:2]),2),'protected',len(protected),'shift mm',round(max(shifts,default=0),2),'max tilt',max((angle(l.get(i)[1]) for i in protected),default=0),flush=True)
 b.planner.guard.close()
if __name__=='__main__':
 print('versions',*[m.__file__ for m in (arm,plan,vision,agent)])
 with Env(engine='isaac',quality='off') as e:
    lab=Lab(e)
    for key in ['repeat/122/32','repeat/122/33','repeat/122/34','repeat/122/36','c/22/17','c/20/11']:
        replay(lab,key,False)
        if 'repeat' in key:replay(lab,key,True)
