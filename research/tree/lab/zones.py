from mesh import *
import itertools
from collections import Counter

g=Routes(); hull=list(hulls(g.guard))

def clusters(az):
 a=sorted(set(az));out=[]
 for _,g in itertools.groupby(enumerate(a),lambda x:x[0]*10-x[1]):
    v=[b for i,b in g];out.append(str(v[0])+('..'+str(v[-1]) if len(v)>1 else ''))
 return ' '.join(out)

def explore(x,y,r,flip=1,pr=0):
 c=np.array([x,y])*.001
 for ang in np.arange(-45,226,15):
    p=c+.001*r*np.array([np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))]);side=1 if p[0]>=0 else -1; print('%4d %4d,%4d'%(ang,*(p*1000).astype(int)),end=' ');opts=[];fails=Counter()
    A=[(yaw,b)for yaw in np.arange(ang-90,ang+91,10)for b in np.arange(.40,.91,.05)]
    d=np.array([[-np.cos(np.deg2rad(yaw)),-np.sin(np.deg2rad(yaw))]for yaw,b in A]);pts=np.array([np.r_[p,.007+.016*np.cos(b)+.014*np.sin(b)]for yaw,b in A]);rot=np.stack([tool(u,b,flip)for u,(yaw,b)in zip(d,A)])
    q,valid=ik(pts,rot)
    for i in np.flatnonzero(valid):
        u,b=d[i],A[i][1];q0=q[i];w=g.fail([q0,q0]);
        if w:fails[w.split(' / ')[-1][:6]]+=1;continue
        diff=clear(np.array([q0,q0]),c)
        if diff<-.012:fails['gap']+=1;continue
        mn=surface(np.array([q0,q0]),c,hull)
        if mn[0]<10:fails[mn[1][4:8]+str(mn[0]//10)] += 1;continue
        opts.append((A[i][0],int(b*100),round(diff*1e3),mn[0],q0))
    print(len(opts),clusters([k[0] for k in opts]), (min(opts,key=lambda k:abs(k[0]-ang)+.25*abs(k[1]-65))[:4]if opts else fails.most_common(2)))

for f in [int(s)for s in sys.argv[1:]] or (1,):explore(0,-65,195,f)
g.close()
