"""Pose recovery on the first observation after a successful or failed regrasp."""
from vis import *
from errors import entries
from collections import Counter

def data(tags):
 for tag in tags:
    for rec in entries(tag):
        if rec['ins'] or not rec['cmd'][0].startswith('stage'): continue
        x=rec['src'];a,b,k=x.split('/');f=rec['f'];xy=rec['goal']; goal=np.r_[xy,HEIGHT[f]]
        src=a+'/'+b+'/'+str(int(k)+1)
        if not (Path(S)/'runs'/src/'label.npz').exists():continue
        cams,lab=load(src);z,c,r=min(lab,key=lambda t:np.linalg.norm(t[1]-goal))
        if z!=f or np.linalg.norm(c-goal)>60:continue
        pts=find(cams)
        if not pts:continue
        primary=min(pts,key=lambda v:np.linalg.norm(v[:2]-xy));center=np.r_[primary[:2],26.]
        yield x,cams,f,c,r,goal,center

def examine(tags):
 counts=[Counter() for i in range(5)];deltas=[[] for i in counts]
 for x,cams,f,c,r,goal,center in data(tags):
    p=fit(cams,center); a=fit(cams,goal,[f]);up=r[2,2]>.9999; h=fit(cams,goal,[f],upright=True); s=fit(cams,np.r_[center[:2],HEIGHT[f]],[f]);
    if not p or not a:continue
    q=fit(cams,a.c,[f]);res=[p,a,s,q,h]; row=[]
    for i,b in enumerate(res):
        if not b:row.append('-');continue
        e=np.arccos(abs(b.r[:,0]@r[:,0]).clip(-1,1))/DEG;d=np.linalg.norm(b.xy-c[:2]);
        t='err' if b.f!=f or up!=b.up else 'center' if d>1.3 and up else 'axis' if up and e>16 and f!='base' else 'ok';counts[i][t]+=1
        row.append(f'{b.f[0]}{b.theta:3.0f}/{d:3.1f}/{e:2.0f} {b.err:.2f} {t:6}')
        if up and b.up:deltas[i].append(d)
    if any('ok' not in e for e in row[:4]) or (not up and h and h.err<a.err+.12):print(x,f,'up' if up else 'not-up',*row,sep=' | ')
 for i,d in enumerate(counts):print(i,d,np.percentile(deltas[i],[50,90,100]).round(2))

if __name__=='__main__':examine(sys.argv[1:])
