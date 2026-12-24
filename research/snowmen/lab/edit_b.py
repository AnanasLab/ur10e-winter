from pathlib import Path
f=Path("project/plan.py");s=f.read_text()
s=s.replace("from dataclasses import dataclass", "from dataclasses import dataclass\nfrom functools import lru_cache\nfrom itertools import islice")
s=s.replace("score=np.minimum(145,gap)-.17*np.linalg.norm(loc,axis=1)-.05*np.linalg.norm(loc-p.xy,axis=1)","score=np.minimum(145,gap)-.14*np.linalg.norm(loc,axis=1)-.04*np.linalg.norm(loc-p.xy,axis=1)")
s=s.replace("return loc[np.argsort(-score-np.where(gap>90,0,-500))[:14]]", "order=np.argsort(-score)\n    return loc[order[gap[order]>76][:12]]")
s=s.replace("def options(p,sites,z):", "def options(p,sites,z,relocate):\n    if relocate:\n        # A grasp accessible near the guard may not permit a full turn. Move inland.\n        for a in range(0,180,15):\n            for b in [0,-15,15,-26,26,-37,37]:\n                for i,xy in enumerate(sites[:4]):\n                    for k in [-1,1]:\n                        yield a*DEG,b,a*DEG,0,k,xy,i*.3+abs(b)*.035\n        return")
s=s.replace("[0,12,-12,21,-21] if p.c[1]<-130 or abs(p.c[0])>500 or not z else [0]", "[0,12,-12,21,-21] if min(x[1] for x in sites)<-120 or p.c[1]<-120 or abs(p.c[0])>500 or not z else [0]")
s=s.replace("[0,15,27,38,47,54,-12]", "[0,16,27,36,45,52,60,-12]").replace("3,10,61)","3,10,61)")
s=s.replace("beta=np.arctan2(-xy[1],xy[0]);\n                    az=(np.array([30,-30,155,205,85,-90]) if i<4 else np.array([30,-30,155,205]))*DEG", "az=np.array([30,-30,195,210,345,165,60,-90] if i<5 else [30,-30,195,210,345])*DEG")
s=s.replace("if (xy@np.array([np.cos(b),np.sin(b)])) < -112 and out>45:continue", "if out>45 and np.cos(b)*xy[0]+np.sin(b)*xy[1] < -112:continue")
s=s.replace("def endpoints(p,sites,z):\n    opt=list(options(p,sites,z));N=len(opt)","def endpoints(p,sites,z,relocate=False):\n    opt=list(options(p,sites,z,relocate))\n    if not opt:return")
s=s.replace("d=np.minimum(depth,(p.c[2]-2.2-13.5*abs(R[:,2,1]))/(-R[:,2,2]))", "d=np.minimum(depth,(p.c[2]-2.2-13.5*abs(R[:,2,1]))/(-R[:,2,2]))")
s=s.replace("goal=np.c_[xy,np.maximum(h,3.8+13.5*abs(T[:,2,1])-d*T[:,2,2])]", "if not z:\n        normal=(T[:,2:3,:]@R.transpose(0,2,1)@p.r)[:,0]\n        h=np.maximum(h,support(\"rest_\"+p.f,-normal)+3.5)\n        if relocate:cost+=.05*np.arccos(normal[:,2].clip(-1,1))/DEG\n    goal=np.c_[xy,np.maximum(h,3.8+13.5*abs(T[:,2,1])-d*T[:,2,2])]")
s=s.replace("    # Deduplicate IK queries at common grasp and placement poses.","    # Deduplicate IK queries at common grasp and placement poses.")
s=s[:s.index("    u=r[:,:,0]*")] + """    u=r[:,:,0];v=r[:,:,2]; y=r[:,:,1]
    pad=u*(wx*.5+5); outer=u*(wx*.5+23)
    pts=[ctr,ctr+pad,ctr-pad,ctr+pad-45*v,ctr-pad-45*v,ctr+outer-77*v,ctr-outer-77*v,
         ctr+outer-111*v,ctr-outer-111*v,ctr-145*v,ctr-188*v,ctr-231*v,ctr-268*v,ctr-315*v,
         ctr-212*v-95*y,ctr-226*v-93*y-40*u,ctr-226*v-93*y+40*u]
    radius=np.tile([37,17,17,19,19,22,22,26,26,60,55,52,55,55,35,34,34],len(t))
    pts=np.stack(pts,1).reshape(-1,3)
    for c,h,d in [(a.xy,69,RAD[a.f]+3) for a in parts]+[(a,151,43) for a in built]:
        low=pts[pts[:,2]<h+radius,:2]-c
        if len(low) and np.any((low*low).sum(1)<(radius[pts[:,2]<h+radius]+d)**2):return False
    return True

class Planner:
    def __init__(self):self.guard=Guard()

    def plan(self,p,parts,built,base=None,relocate=False):
        z=0 if base is None else 44 if p.f==scarf else 86
        sites=staging(p,parts,built) if not z else [base.xy]
        if not len(sites):return
        avoid=[a for a in parts if a is not p and a is not base]
        candidates=endpoints(p,sites,z,relocate)
        height=216 if built else 162

        @lru_cache(None)
        def approach(end,R,w,dz):
            end=np.array(end);R=np.array(R).reshape(3,3)
            q=ik([end+Z*(max(height,end[2]+85)-end[2]),end+Z*dz,end],R)
            if not np.isfinite(q).all() or abs(np.diff(q[:,5])).max()>3.5:return
            if not clear(q,w+19,avoid,built):return
            vs=[target(u,.001*(w+19)) for u in [Q0,*q]]
            if any(self.guard.path(a,b) for a,b in zip(vs,vs[1:])):return
            if self.guard.path(target(q[2],.001*(w-6.5)),vs[3]):return
            return q

        for cost,a,b,r,t,w,goal in islice(candidates,1300):
            left=approach(tuple(a),tuple(r.ravel()),w,42)
            if left is None:continue
            right=approach(tuple(b),tuple(t.ravel()),w,35)
            if right is None or abs(left[0,5]-right[0,5])>3.5:continue
            if self.guard.path(target(left[0],w*.001),target(right[0],w*.001)):continue
            path=np.vstack([Q0,left,left[1::-1],right,right[1:],Q0])
            if clear(path,w+19,avoid,built):return Move(p,goal,t@r.T@p.r,float(w),path,cost,bool(z))
"""
f.write_text(s)
