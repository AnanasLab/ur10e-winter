from data import *
from motion import *
from sorbonne_control.control import *
from collections import Counter

g=Guard();cnt=Counter();succ=Counter()
def why(q,ok):
 if not ok.all():return 'ik'+str(np.flatnonzero(~ok).tolist())
 if abs(np.diff(q,axis=0)).max()>1.:return 'wrap'
 a=[target(r,WIDTH)for r in q]
 for j,(x,y) in enumerate(zip(a,a[1:])):
    w=g.path(x,y)
    if w:return str(j)+'_'+w.replace('arm_','').replace(' / ','_')
 return 'ok'
for s in (sys.argv[1:] or [40,41,43]):
 o,truth=load(s,());ctr=truth[-1][2][:2,3]
 for k,size,t in truth[:-1]:
    p=t[:2,3];L=np.linalg.norm(ctr-p);d=(ctr-p)/L;side=int(np.sign(p[0]));a=p-.092*d;b=ctr-.22*d
    print(s,k,*np.rint(p*1000).astype(int),*np.rint(d*100).astype(int),end=': ');opts=[]
    for flip in (1,-1):
        for tilt in (0,-.27,-.55):
            q,ok=stroke(a,b,flip,.50,tilt);w=why(q,ok)
            if w=='ok':
                x=target(perch(side),WIDTH);wa=g.path(x,target(q[0],WIDTH));wb=g.path(x,target(q[-1],WIDTH));
                if wa or wb:w='exit'+str(wa or wb)
            if w=='ok':opts.append((flip,tilt))
            cnt[w.split('_')[-1][:6]]+=1
            print(w,end=' ')
    print(opts);succ[side,bool(opts)]+=1
print(succ,cnt)
