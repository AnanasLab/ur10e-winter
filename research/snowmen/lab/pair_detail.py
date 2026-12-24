from check_last import *
import inspect
s=inspect.getsource(plan.clear).replace('def clear','def envelopes').split('    for c, h, d in')[0]+'    return pts.reshape(len(t),-1,3),radius[:len(radii)]\n'
exec(s,plan.__dict__)
def study(key):
 b,ps,cams=state(key);towers=b.towers
 for p in ps[:2]:
    others=[q for q in ps if q is not p];obs=min(others,key=lambda x:np.linalg.norm(x.xy-p.xy)); sites=plan.staging(p,ps,towers)
    opts={};print('from',p,'near',obs)
    for cost,a,u,r,t,w,g in plan.endpoints(p,sites,0,True):
        k=tuple(r.ravel())
        if k in opts:continue
        q=plan.ik([a+arm.Z*(216-a[2]),a+arm.Z*42,a],r)
        if not np.isfinite(q).all() or abs(np.diff(q[:,5])).max()>3.5:continue
        pts,rad=plan.envelopes(q,w+19,others,[])
        d=np.linalg.norm(pts[:,:,:2]-obs.xy,axis=-1)-rad-vision.RAD[obs.f]-3;d[pts[:,:,2]>69+rad]=np.inf
        approach_angle=round(np.arctan2(r[1,0],r[0,0])/arm.DEG)
        opts[k]=(d.min(),d[:,1:].min(),approach_angle,round(np.arccos((-r[2,2]).clip(-1,1))/arm.DEG),np.unravel_index(d.argmin(),d.shape),np.round(pts[-1,0],1),w)
    for f in (0,1):
        print('k',f)
        for a,b0,j,h,m,ctr,w in sorted(opts.values(),key=lambda x:-x[f])[:4]:print(round(a,2),round(b0,2),'angle',j,'pitch',h,tuple(map(int,m)),ctr,round(w,1))
if __name__=='__main__':study(sys.argv[1])
