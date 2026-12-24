"""Ray calibration stress on recorded Isaac RGB. No backend. No changes to the archive."""
from vis import load, np, cv, S, DEG, Path
from agent import Builder
from scipy.optimize import linear_sum_assignment
import csv

# Same angular field and K; rectify three non-ideal cameras, leaving shoulder_down alone.
remaps={}
def test(seed,rectified,zero_d):
    cams,labels=load(seed)
    for v in cams:
        if rectified and np.any(v.D):
            size=tuple(reversed(v.im.shape[:2]))
            token=(v.key,size,v.K.tobytes(),v.D.tobytes())
            if token not in remaps:
                remaps[token]=cv.initUndistortRectifyMap(v.K,v.D,None,v.K,size,cv.CV_32FC1)
            v.im=cv.remap(v.im,*remaps[token],cv.INTER_LINEAR)
        if zero_d:v.D=np.zeros_like(v.D)
    est=Builder(None).scan(cams)
    # The hidden states enter only this scoring block.
    diag=dict(seed=seed,rectified=int(rectified),zero_d=int(zero_d),objects=len(labels),estimates=len(est),standing=sum(r[2,2]>.999 for _,_,r in labels),ok=0,pose=0,up=0,false_up=sum(p.up for p in est))
    xx=[];paired=[]
    if est:
        dist=np.array([[np.linalg.norm(c[:2]-p.xy) for p in est] for _,c,_ in labels])
        for a,b in zip(*linear_sum_assignment(dist.clip(max=30))):
            f,c,r=labels[a];p=est[b]
            if p.f!=f or dist[a,b]>=30:continue
            diag['ok']+=1
            diag['pose']+=int(dist[a,b]<4 and p.r[:,2]@r[:,2]>np.cos(20*DEG))
            if p.up and r[2,2]>.999:
                diag['up']+=1;diag['false_up']-=1;xx.append((f,p.xy-c[:2]))
    paired=[np.linalg.norm(x-y) for a,x in xx for b,y in xx if a=='base' and b!='base']
    return diag,[np.linalg.norm(x) for _,x in xx],paired

def pct(vals):
    return list(np.round(np.percentile(vals,[50,90]),3)) if len(vals) else ['','']

stats=[]
for rectified,zero_d in [(0,0),(1,0),(1,1),(0,1)]:
    rows,xs,diffs=[],[],[]
    for seed in range(16):
        d,x,y=test(seed,rectified,zero_d);rows.append(d);xs.extend(x);diffs.extend(y)
    rec=dict(rectified=rectified,zero_d=zero_d)
    for key in list(rows[0])[3:]:rec[key]=int(sum(v[key] for v in rows))
    rec['p50_mm'],rec['p90_mm']=pct(xs);rec['pairs']=len(diffs);rec['pair_p50_mm'],rec['pair_p90_mm']=pct(diffs)
    assert rec['objects']==183 and rec['standing']==38
    print(dict((k,float(v) if type(v) is np.float64 else v) for k,v in rec.items()),flush=True);stats.append(rec)
assert stats[0]['ok']==181 and stats[0]['pose']==168 and stats[0]['pair_p50_mm']==.430
with (Path(S)/'evidence/lens.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
