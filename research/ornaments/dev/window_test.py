"""Visibility vs geometric occlusion at expected seats; evaluate colour support on saved views."""
from data import *
from vision import cameras, crown
from magnets import sockets, sites, shape, fit, Z
from collections import Counter
from motion import rest

def measure(views,top,actual):
    for i,pt in enumerate(sites(top)):
        if i not in (0,1,2,7,8,12,13):continue
        mid = pt + [0, 0.00060, 0.0046]
        maps = []
        for c in views:
            if (mid-c.o)@c.R[:,2]<.15:continue
            v=shape(c,mid,Z,cup=True)
            if v is not None and v[-1].max()>.09:maps.append(v)
        loc=mid;score=0;ss=[]
        if maps:
            m,ss=fit(maps,mid,np.eye(4),np.array([.007,.007,.0055]),[.0012,.0004]);loc=m-.0043*Z;score=ss.sum()
        truth=actual.get(i)
        good=truth is not None and np.linalg.norm(pt-truth)<.010
        err=np.linalg.norm(loc-truth)*1000 if truth is not None else -1
        yield i,good,score,err,[round(float(s),2) for s in ss]

def run():
    cnt=Counter();res=[]
    names=[str(i) for i in range(17,29)]+[p.stem for p in Path('data').glob('*-starcheck.pkl')]
    for filename in sorted(names):
        o,R,_=read(filename); v=cameras(o)
        if max(abs(o['q']-rest))>.004:continue
        top=crown(v)
        if top is None and '-starcheck' in filename:
            top=R['leader'][:3,3]+Z*.596
        if top is None:continue
        sites3=np.array(list(sites(top)))
        actual={int(np.linalg.norm(sites3-t[:3,3],axis=1).argmin()):t[:3,3] for k,t in R.items() if k.startswith('noel')}
        for i,good,score,err,ss in measure(v,top,actual):
            res.append((filename,i,good,score,err,ss));cnt[i,good,score>.62]+=1
    print('views',len(res)//7)
    for i in (0,1,2,7,8,12,13):
        hits=[r for r in res if r[1]==i and r[2]];absent=[r for r in res if r[1]==i and not r[2]]
        print(i, 'visible',sum(r[3]>.62 for r in hits),'true',len(hits), 'min',round(min((r[3] for r in hits),default=0),2),'absent',len(absent),'max',round(max((r[3] for r in absent),default=0),2))
        for f,j,ok,score,err,ss in hits:
            if score<.62:print(' ',f,round(score,2),round(err,1),'mm',ss)
if __name__=='__main__':run()
