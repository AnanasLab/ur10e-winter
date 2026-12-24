from vision import *
from magnets import *

def shape(c,mid,ax,r=.0066,h=.00395,cup=False):
    n=np.cross(c.o-mid,ax); n/=np.linalg.norm(n);s=np.cross(n,ax)
    t=np.linspace(0,2*np.pi,20)[:,None]
    rim=n*np.sin(t)+s*np.cos(t)
    if cup:ring=np.vstack([rim*R*.001+ax*(z-4.6)*.001 for R,z in [(8.,0),(9.,.92),(9.,4.28),(7.,9.2)]])
    else:ring=np.vstack([rim*r+h*ax,rim*r-h*ax])
    uv=c.project(mid+ring)-c.project(mid)
    half=int(np.max(np.abs(uv))*1.6)+2; size=2*half+1
    img,off=c.crop(mid,half*3)
    if any(v<size for v in img.shape[:2]):return
    def fill(scale):
        mask=np.zeros((size,size),np.float32)
        hull=cv2.convexHull(np.round(16*(scale*uv+half)).astype(np.int32))
        cv2.fillConvexPoly(mask,hull,1.,shift=4)
        return mask
    eps=1/max(half,1);pos=fill(.90-eps);neg=fill(1.48)-fill(1.04-eps)
    filt=pos/pos.sum()-.72*neg/max(neg.sum(),1.)
    m=red(img)
    return c,off,cv2.filter2D(m,-1,filt,borderType=cv2.BORDER_CONSTANT)


def fit(maps,p,R,span,stride,n=5):
    m=p
    for h in stride:
        pts=m+np.mgrid[-n:n+1,-n:n+1,-n:n+1].reshape(3,-1).T*h
        base=pts@R[:3,:3].T+R[:3,3]
        scores=np.array([lookup(im,c.project(base)-off) for c,off,im in maps])
        idx=np.argmax(scores.sum(0)-.16*np.sum(((pts-p)/span)**2,axis=1))
        m=pts[idx]
    return m,scores[:,idx]


def locate(views,top):
    for i,pt in enumerate(sites(top)):
        mid=pt+[0,.00060,.0046];maps=[]
        for c in views:
            if (mid-c.o)@c.R[:,2]<.15:continue
            v=shape(c,mid,Z,cup=True)
            if v is not None and v[-1].max()>.09:maps.append(v)
        if not maps: continue
        m,ss=fit(maps,mid,np.eye(4),np.array([.007,.007,.0055]),[.0012,.0004]);
        if ss.sum()>.18:yield i,m-.0046*Z,ss

if __name__=='__main__':
 from data import *
 import time
 D=[]
 for i in range(17,29):
  o,R,S=read(i); rig=cameras(o); top=crown(rig); cands=np.array([T[:3,3] for k,T in R.items() if k.startswith('noel')]);ref=R['leader'][:3,3]+.596*Z
  t=time.monotonic();cups={i:(p,s) for i,p,s in locate(rig,top)}
  print('time',i,round(time.monotonic()-t,3))
  for j,pt in enumerate(sites(ref)):
   ds=np.linalg.norm(cands-pt,axis=1);k=ds.argmin()
   if ds[k]>.04:
    if j in cups:print('FP',j,cups[j][1].round(2))
    continue
   v=(cups[j][0]-cands[k])*1e3 if j in cups else np.ones(3)*np.nan
   D.append([j,*v,cups[j][1].sum() if j in cups else np.nan])
   if np.linalg.norm(v)>2.7 and j in [0,1,7,8,9,12,13,14]:print('miss',j,v.round(2),cups[j][1].round(2))
 for j in range(16):
  d=np.array([v[1:] for v in D if v[0]==j]);print(j,len(d),np.isnan(d[:,0]).sum(),np.nanmean(d,0).round(2),np.nanstd(d,0).round(2))
