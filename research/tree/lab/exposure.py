"""Offline sensitivity on saved participant images; evaluator poses are only for reporting."""
from data import *
from check import seeds
from scipy.optimize import linear_sum_assignment
from agent import mm, norm
from time import perf_counter


def transform(rgb,f):
    g,a,t=f
    return np.clip((rgb.astype('f')/255)**g*(255*a)*np.array([1+t,1,1-t],dtype='f'),0,255).astype('uint8')


def test(fn=treetop,det=look,nums=seeds):
    t0=perf_counter(); rows={}
    for i in nums:
        o,truth=load(i,('left','right'))
        pts=np.array([v[:2,3]for k,d,v in truth]);sid=[scan(i,s,o) for s in (-1,1)]
        for f in [(1,1,0),(1,.72,.08),(1,1.22,-.08),(1.2,1,0),(.80,1,0)]:
            c=fn(dict(o,images={k:transform(v,f)for k,v in o['images'].items()}));ok=c is not None
            err=norm(c-pts[-1]) if ok else 1
            if not ok:c=pts[-1]
            gifts=[g[0] for s,x in zip((-1,1),sid)for g in det(dict(x,images={'wrist':transform(x['images']['wrist'],f)}),c,s)]
            cost=norm(pts[:-1,None]-np.array(gifts).reshape(-1,2),axis=-1)
            r,k=linear_sum_assignment(np.minimum(.035,cost));hits=sum(cost[r,k]<.02);fp=len(gifts)-sum(cost[r,k]<.03)
            rows.setdefault(f,[]).append((err<.012,ok,err*1000,hits,fp))
    for f,arr in rows.items():
        a=np.array(arr);v=a[:,2];print('CAST',f,'tip <12 / total / mm p50,p95,max',int(a[:,0].sum()),len(arr),np.round(np.percentile(v,[50,95,100]),1),'det<20',int(a[:,3].sum()),len(arr)*7,'fp',int(a[:,4].sum()),flush=True)
    print('elapsed',round(perf_counter()-t0,1))
if __name__=='__main__':test(nums=seeds[::int(sys.argv[1]) if len(sys.argv)>1 else 1])
