from v4c import *
from motion import *
from collections import Counter
from time import perf_counter
from itertools import product

def scene(seed):
    o,t=load(seed,('left','right'));tree=treetop(o)
    yield from ((side,tree,look4(scan(seed,side,o),tree,side),t) for side in (-1,1))


def reason(g,a,b,side,tree,verbose=False):
    d=(b-a)/norm(b-a)
    s,e=angs(a,b,side)
    stop_reason=Counter();start_reason=Counter();stops=starts=0
    for f in (1,-1):
        p,r=poses(a,d,*np.array(s).T,f);t,w=poses(b,d,*np.array(e).T,f)
        q,ok=ik(np.vstack((p+[0,0,.135],p,t)),np.vstack((r,r,w)))
        for j in np.flatnonzero(ok[2*len(s):]):
            v=q[2*len(s)+j];path=v[None]
            why=g.guard.path(target(v,WIDTH),target(v,WIDTH))
            if why:stop_reason[why]+=1;continue
            if clear(path,tree)<.006:stop_reason['gap']+=1;continue
            stops+=1
            break
        for i in np.flatnonzero(ok[:2*len(s)].reshape(2,-1).all(0)):
            path=np.vstack((g.look[side],q[i],q[i+len(s)]))
            why=g.fail(path)
            if why:start_reason[why]+=1;continue
            if clear(path,tree)<.006:start_reason['gap']+=1;continue
            starts+=1
            break
        if stops and starts:break
    if verbose:print('start',starts,start_reason.most_common(3),'end',stops,stop_reason.most_common(3))
    return 'S' if not starts and stops else 'A' if not stops and starts else 'X' if not starts and not stops else 'P'


def candidates(gifts,tree,side,g,truth,deglist=range(-50,91,10),occ=[]):
    bar=0
    for i,(p,sz,theta,area) in enumerate(gifts):
        dist=norm(p-tree);idx=np.argmin([norm(v[:2,3]-p)for _,_,v in truth[:-1]]);k,dim,t=truth[idx]
        if side*p[0]<-.01 or dist<.212 or sz.min()<.037 or sz.min()>.15:continue
        obstacles = [(a[0],size(a)) for j,a in enumerate(gifts) if j!=i]+occ
        fill = area*.002**2 / sz.prod()
        lead = np.clip(sz.min()*.34+.029,.051,.069)
        if fill<.69:lead -= .006
        radius=size(gifts[i]);s=''
        for deg in deglist:
            rad = np.deg2rad(deg)
            u = np.array([side*np.cos(rad),np.sin(rad)])
            goal = tree + (RADIUS-.017)*u
            d = (goal-p)/norm(goal-p)
            b = goal - d*lead
            if norm(b-tree)<.175:s+='.';continue
            h=np.array([np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))]);c=abs(h@d)
            ext=(c*sz[0]+np.sqrt(max(0,1-c*c))*sz[1])*.5
            distance = np.clip(ext+.027-.03*max(0,.95-fill),.070,.124)
            avail = min(((np.array([.639,.254])+np.sign(d)*p)/np.maximum(abs(d),1e-6)))
            if avail<distance-.019:s+='W';continue
            a = p - d*min(avail,distance)
            if norm(b-a)<.063:s+='.';continue
            margin = .08
            for pos,r in obstacles:
                closest = a+np.clip(d@(pos-a),0,d@(goal-a))*d
                gap=norm(closest-pos)-r-(.038 if d@(pos-p)<-.035 else radius)
                margin = min(margin,gap)
            if margin<-.007:s+='O';continue
            path=next(possible(g,a,b,side,tree),None)
            s+=reason(g,a,b,side,tree) if not path else '+'
        print('%6s %3d %s %s %3d %s'%(k,mm(dist),str(mm(p)).ljust(14),str(mm(sz)).ljust(12),mm(fill*.1),s));bar+=int('+' in s)
    return bar

if __name__=='__main__':
 g=Routes();cnt=0;t0=perf_counter()
 for n,seed in enumerate(list(map(int,sys.argv[1:])) or [40,47,108,116,41,43,50,106,120,121,122,123]):
    s=0
    for side,tree,gifts,truth in scene(seed):
        if side==-1:print(seed,mm(tree),'-50..90')
        s+=candidates(gifts,tree,side,g,truth)
    cnt+=s
    print('potential',seed,s,round(cnt/(n+1),2),round(perf_counter()-t0,1),flush=True)
 g.close()
