from vis import *
import arm,plan
from plan import *
from collections import Counter

def scene(i,built=[],ex=[]):
 cams,lab=load(i); ps=detect(cams);parts=[p for p in ps if p is not None and p.n>=2 and p.err<2.6 and all(np.linalg.norm(p.xy-x)>70 for x in built+ex)];return parts

def blocked(p,parts,built,base=None):
 z=0 if base is None else 44 if p.f=='scarf' else 86
 sites=staging(p,parts,built) if not z else [base.xy];avoid=[a for a in parts if a is not p and a is not base];height=211 if built else 162
 from itertools import islice
 T=time.monotonic();cand=list(islice(endpoints(p,sites,z),4000));cnt=Counter();guard=Guard()
 print(p,'total',len(cand),'prep',round(time.monotonic()-T,3),end=' ')
 opt=set();uniq=set()
 for start in range(0,len(cand),64):
    g=cand[start:start+64];paths=[];rs=[]
    for _,a,b,r,t,w,_ in g:
        paths.append([a+(height-a[2])*Z,a+42*Z,a,b,b+35*Z,b+(max(height,b[2]+85)-b[2])*Z]);rs.append([r]*3+[t]*3)
    qs=ik(np.vstack(paths),np.vstack(rs)).reshape(-1,6,6)
    for idx,((cost,a,b,r,t,w,goal),q) in enumerate(zip(g,qs),start):
        uniq.add(r.round(1).tobytes())
        if not np.isfinite(q).all() or abs(np.diff(q[:,5])).max()>3.5:cnt['ik']+=1;continue
        path=np.vstack([Q0,q[:3],q[1::-1],q[:2:-1],q[4:],Q0]);width=float(w)+19
        if not clear(path,width,avoid,built):cnt['prox']+=1;continue
        vs=[target(u,width*.001) for u in path]
        if any(reason:=guard.path(vs[i],vs[j]) for i,j in [(0,1),(1,2),(2,3),(5,6),(6,7),(7,8),(10,11)]):cnt[reason]+=1;continue
        if guard.path(target(q[2],.001*(w-5)),vs[3]) or guard.path(target(q[3],.001*(w-5)),vs[8]):cnt['jaw']+=1;continue
        cnt['valid']+=1;opt.add(idx);break
    if opt:break
 print('unique',len(uniq),'reasons',cnt.most_common(5))

def collision():
 built=[np.array([-32.5,85.5]),np.array([559.,-4.2])];parts=scene('a/3/11',built)
 pl=Planner();p=min(parts,key=lambda p:np.linalg.norm(p.xy-[103,65]));m=pl.plan(p,parts,built);print('collision',m)
 if not m:return
 ts,rs=poses(m.q);print('waypoints',ts.round(0))
 from sorbonne.model import ARM,shape_pose
 from sorbonne_control.control import poses as links
 # closest sampled points from the known robot hulls to first figure axis
 import itertools
 for i in [3,4,5,6,7]:
    best=(np.inf,)
    for s in np.linspace(0,1,13):
        q=(1-s)*m.q[i]+s*m.q[i+1];l=links(target(q,.074))
        for g in ARM['attachments']:
            h=np.linalg.inv(TABLE)@l[g['body']]@shape_pose(g)
            if 'vertices' in g:v=(np.asarray(g['vertices'])@h[:3,:3].T+h[:3,3])*1000
            else:
                size=g['size'];v=np.array(list(itertools.product([-1,1],repeat=3)))*size*.5@h[:3,:3].T*1000+h[:3,3]*1000
            x=np.linalg.norm(v[:,:2]-built[0],axis=1);d=np.hypot(x,np.maximum(v[:,2]-143,0))
            if d.min()<best[0]:best=(round(d.min(),2),g['name'],round(float(s),2),v[d.argmin()].round(1))
    print(i,best)

if __name__=='__main__':
 from arm import TABLE
 collision()
 for sceneid in ('a/11/0','a/14/0','a/6/18'):
    built=[] if 'a/6' not in sceneid else [np.array([268,60]),np.array([24,155])]
    parts=scene(sceneid,built)
    print(sceneid)
    for p in parts:blocked(p,parts,built)
