from data import *
from vision import *
from magnets import *
from hang import *
from glob import glob
for name in sorted(glob("data/*-*-*-seen.pkl")):
 src=name[5:-4];arg=src.split("-")[1]
 o,R,(k,w,b,cup,tcp)=read(src);v=cameras(o);p=R[k][:3,3];u=R[k][:3,2];ctr=p+u*(.00788+w/2); g=offset(w)+Z*.017; eye=cap(w,b,g); m=np.linalg.inv(tcp)@np.r_[ctr,1];print(src,"width",w,"err",((m[:3]-eye)*1e3).round(2))
 pics=[]
 for c in v:
    uv=c.project(p);im,off=c.crop(p,165);frame=np.zeros((332,332,3),np.uint8);frame[:im.shape[0],:im.shape[1]]=im;pics.append(frame)
    center=c.project(ctr);est=c.project(tcp[:3,:3]@eye+tcp[:3,3]);a,s=c.crop(ctr,22)
    if a.size:
        y,x=np.nonzero(red(a)>.2);print(c.name,center.round(1),"dxy",(center-est).round(1),"pix",len(x),"diff",(np.array([np.mean(x),np.mean(y)])+s-center).round(1))
 cv2.imwrite(f"dev/view{src}.png",np.concatenate(pics,axis=1)[:,:,::-1])
