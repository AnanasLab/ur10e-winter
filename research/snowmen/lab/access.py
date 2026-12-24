"""Endpoint and path coverage for inversions on captured RGB."""
from vis import *
import importlib,os,sys
sys.path.insert(0,S+'/'+os.environ.get('PR','work'))
import plan,arm,agent,vision
from collections import Counter
from functools import partial
T={
 'd/25/18':[[144.3,179.1],[-144.1,-11.2]],
 'd/25/19':[[144.3,179.1],[-144.1,-11.2]],
 'd/25/20':[[144.3,179.1],[-144.1,-11.2]],
}

def compute(key,inds=(0,)):
    cams,lab=load(key)
    builder=agent.Builder(None);builder.towers=[np.array(a) for a in T.get(key,[])]
    parts=builder.scan(cams);print(key,parts)
    for i in inds:
        p=parts[i];sites=plan.staging(p,parts,builder.towers)
        built=builder.towers;avoid=[q for q in parts if q is not p];guard=plan.Guard();height=216 if built else 162;counts=Counter();first={}; choices=Counter()
        from functools import lru_cache
        @lru_cache(None)
        def approach(end,R,w,dz):
            end=np.array(end);R=np.array(R).reshape(3,3)
            q=arm.ik([end+Z*(max(height,end[2]+85)-end[2]),end+Z*dz,end],R)
            if not np.isfinite(q).all() or abs(np.diff(q[:,5])).max()>3.5:return 'ik'
            if not plan.clear(q,w+19,avoid,built):return 'part'
            vs=[plan.target(u,.001*(w+19)) for u in [arm.Q0,*q]]
            for k,(a,b) in enumerate(zip(vs,vs[1:])):
                reason=guard.path(a,b)
                if reason:return 'guard'+str(k)
            if guard.path(plan.target(q[2],.001*plan.closed(p,w)),vs[3]):return 'jaw'
            return q
        start=time.monotonic()
        for k,(cost,a,b,r,t,w,goal) in enumerate(plan.endpoints(p,sites,0)):
            if k>9000:break
            angle=round(np.arccos((-r[2,2]).clip(-1,1))/DEG);out=round(np.arccos(-t[2,2])/DEG);theta=round(np.arccos((t@r.T@p.r)[2,2])/DEG)
            left=approach(tuple(a),tuple(r.ravel()),w,42)
            if isinstance(left,str):why='pick-'+left
            else:
                right=approach(tuple(b),tuple(t.ravel()),w,35)
                if isinstance(right,str):why='place-'+right
                elif abs(left[0,5]-right[0,5])>3.5:why='spin'
                elif guard.path(plan.target(left[0],w*.001),plan.target(right[0],w*.001)):why='guard'
                else:
                    path=np.vstack([arm.Q0,left,left[1::-1],right,right[1::-1],arm.Q0])
                    if not plan.clear(path,w+19,avoid,built):why='sweep'
                    else:why='ok'
            counts[(angle,why)]+=1
            first.setdefault((angle,why),k)
            if k==1299 or why=='ok':
                print(k,angle,out,theta,why,np.round(time.monotonic()-start,3),'sec',np.round([a,b],1));
                if why=='ok':break
        print(counts);print(first)

if __name__=='__main__':
    for k in sys.argv[1:]:compute(k)
