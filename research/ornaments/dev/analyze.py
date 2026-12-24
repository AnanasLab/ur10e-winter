from data import *
from vision import *
from spheres import *
from magnets import *
from hang import *
from glob import glob

def show(views,before,p,r=.03):
 stats=[]
 for c,B in zip(views,before):
    uv=c.project(p);pix=c.K[0,0]*r/np.linalg.norm(c.o-p);border=int(pix*1.6)+2
    img,off=c.crop(p,border)
    if img.shape[0]<border or img.shape[1]<border or (p-c.o)@c.R[:,2]<=.1:continue
    b,off=B.crop(p,border)
    if b.shape!=img.shape:continue
    y,x=np.indices(img.shape[:2]);m=np.hypot(x+off[0]-uv[0],y+off[1]-uv[1])/pix
    change=np.abs(cv2.blur(img,(3,3)).astype(float)-cv2.blur(b,(3,3))).max(-1)
    df=np.clip((change-15)/26,0,1)
    stats.append((c.name[:2],*[round(df[(m<d)&(m>d-.5)].mean(),2) for d in [.5,1,1.5]]))
 return stats
for name in sorted(glob("data/*-starcheck.pkl")+glob("data/*-check.pkl")):
 src=name[5:-4];arg=src.split("-")[1]
 o,R,(k,w,b,cup,tcp)=read(src);v=cameras(o);be=cameras(read(arg)[0]);top=crown(be)
 if k is None:
    print(src,"star",show(v,be,top+.11*Z,.05));continue
 print(src,"post",show(v,be,cup-(w/2+.008)*Z,w/2), (R[k][:3,3]*1e3).round(),w)
