from vision import *
from magnets import red
from motion import fk,offset
from hang import cap


def template(c,mid,ax):
    # The complete projection of a short cylindrical cap is centred at
    # the axial midpoint, not at the centre of its outer disk.
    if np.dot(c.o-mid,ax)<np.linalg.norm(c.o-mid)*.06:return
    n=np.cross(c.o-mid,ax); n/=np.linalg.norm(n);s=np.cross(n,ax)
    t=np.linspace(0,2*np.pi,20)[:,None]
    rim=.0066*(n*np.sin(t)+s*np.cos(t))
    ring=np.vstack([rim+.00395*ax,rim-.00395*ax]);uv=c.project(mid+ring)-c.project(mid)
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


def measure(views,tcp,origin,eye):
    R=tcp[:3,:3];ax=eye-origin;ax/=np.linalg.norm(ax);mid=eye-.00394*ax
    maps=[v for c in views if (v:=template(c,R@mid+tcp[:3,3],R@ax)) is not None]
    m=mid
    for n,h in [(8,.002),(4,.0005)]:
        pts=m+np.mgrid[-n:n+1,-n:n+1,-n:n+1].reshape(3,-1).T*h
        base=pts@R.T+tcp[:3,3]
        scores=np.array([lookup(im,c.project(base)-off) for c,off,im in maps])
        idx=np.argmax(scores.sum(0)-.16*np.sum(((pts-mid)/.015)**2,axis=1))
        m=pts[idx]
    return m+.00394*ax,scores[:,idx]

if __name__=='__main__':
 from data import *
 from glob import glob
 for name in sorted(glob('data/*-*-*-seen.pkl')):
    o,S,(k,w,b,cup,tcp)=read(name[5:-4]);v=cameras(o);p=S[k][:3,3];u=S[k][:3,2];ctr=p+u*(.00788+w/2); g=offset(w)+Z*.017; eye=cap(w,b,g); m=np.linalg.inv(tcp)@np.r_[ctr,1]
    pred,s=measure(v,tcp,g,eye);err=pred-m[:3]
    print(name[5:-9],w,'pred',((pred-eye)*1000).round(1),'s',s.round(2),'error',(err*1000).round(1),'total',round(np.linalg.norm(err)*1e3,2),'angle',np.round(np.degrees(np.arccos(u@tcp[:3,:3]@(eye-g)/np.linalg.norm(eye-g))),1))
