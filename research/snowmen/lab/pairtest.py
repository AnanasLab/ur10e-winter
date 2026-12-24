from check_last import *
from collections import Counter
from functools import lru_cache

def test(key,kind,alt=False):
 b,ps,cams=state(key);p=next(x for x in ps if x.f==kind);others=[q for q in ps if q is not p];guard=b.planner.guard; towers=b.towers;sites=plan.staging(p,ps,towers)
 record=Counter();obj=Counter();pathfail=0
 @lru_cache(None)
 def end(A,R,w,dz):
    A=np.array(A);R=np.array(R).reshape(3,3);q=plan.ik([A+arm.Z*(216-A[2]),A+arm.Z*dz,A],R)
    if not np.isfinite(q).all() or abs(np.diff(q[:,5])).max()>3.5: return 'ik'
    if not plan.clear(q,w+19,[],towers):return 'tower'
    if not plan.clear(q,w+19,others,[]):return 'part'
    vs=[plan.target(u,.001*(w+19)) for u in [arm.Q0,*q]]
    if any(guard.path(a,c) for a,c in zip(vs,vs[1:])):return 'guard'
    return q
 for cost,a,u,r,t,w,g in plan.endpoints(p,sites,0,alt):
    left=end(tuple(a),tuple(r.ravel()),w,42)
    if isinstance(left,str):record['left-'+left]+=1;continue
    right=end(tuple(u),tuple(t.ravel()),w,35)
    if isinstance(right,str):record['right-'+right]+=1;continue
    if abs(left[0,5]-right[0,5])>3.5 or guard.path(plan.target(left[0],w*.001),plan.target(right[0],w*.001)): record['guard/turn']+=1;continue
    path=np.vstack([arm.Q0,left,left[1::-1],right,right[1::-1],arm.Q0]);rot=round(np.arctan2(r[1,0],r[0,0])/arm.DEG)
    if not plan.clear(path,w+19,others,towers):
        pathfail+=1
        for k in range(len(path)-1):
            for i,c in enumerate(others):
                if not plan.clear(path[k:k+2],w+19,[c],[]):obj[('part',i,k)]+=1
            for i,c in enumerate(towers):
                if not plan.clear(path[k:k+2],w+19,[],[c]):obj[('tower',i,k)]+=1
        continue
    print('found',cost,g,w,rot);break
 print(kind,alt,'records',record,'pathfail',pathfail,'objects and segments',obj)

if __name__=='__main__':
 for k in ('base','scarf'):
    for alt in (False,True):test(sys.argv[1],k,alt)
