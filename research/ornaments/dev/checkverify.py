from checkviews import *

def per_view(old,c,p,r):
    if (p-c.o)@c.R[:,2]<.1:return 0,0,0,0,0,0,0
    uv=c.project(p);pix=c.K[0,0]*r/np.linalg.norm(c.o-p);border=int(pix*1.6)+2
    img,off=c.crop(p,border);b,_=old.crop(p,border)
    if min(img.shape[:2])<border or b.shape!=img.shape:return 0,0,0,0,0,0,0
    y,x=np.indices(img.shape[:2]);m=np.hypot(x+off[0]-uv[0],y+off[1]-uv[1])/pix
    if np.count_nonzero(m<.7)<pix**2:return 0,0,0,0,0,0,0
    change=np.abs(cv2.blur(img,(3,3)).astype(float)-cv2.blur(b,(3,3))).max(-1)
    df=np.clip((change-15)/26,0,1)
    v=c.project(p+.8*r*Z)-uv
    z=((x+off[0]-uv[0])*v[0]+(y+off[1]-uv[1])*v[1])/(max(np.linalg.norm(v),1)*pix)
    m1=(m<.78); outer=df[(m>1.17)&(m<1.6)].mean();top=m1&(z>.10); down=m1&(z<-.10)
    if not top.any() or not down.any(): return 0,0,0,0,0,0,0
    a=df[m1].mean()-.47*outer; b=df[top].mean()-.47*outer;c=df[down].mean()-.47*outer
    # Relative contrast in 2 small caps and the general region. No shift model.
    best=min(a,b);pen=max(0,c-b); smooth=a-.62*pen
    strict=.7*b+.3*a
    return a,b,c,best,smooth,strict,min(a,b+.1)

for name,k,idx,near,d,dz,p,r,start,after in samples(sys.argv[1:] or ['spruce','holly','arch','pine','sprig','berries','fir','cones']):
    values=np.array([per_view(s,v,p,r) for s,v in zip(start,after)])
    if near and idx<=2 or d>.01 or (values.max(0)[0]>.4 and values.max(0)[4]<.38):
        print(name,k,idx,'ok' if d<.01 else 'no',round(d*1000),dz,'max',np.round(values.max(0),2).tolist(), 'each',np.round(values[:,:3],2).tolist())
