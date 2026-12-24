from data import *
from vision import *
for src in sys.argv[1:]:
 o,R,(k,w,b,cup,tcp)=read(src);p=R[k][:3,3];u=R[k][:3,2];ctr=p+u*(.0075+w/2);pics=[]
 for c in cameras(o):
  uv=c.project(p);im,off=c.crop(p,165); print(src,c.name,uv.round(2),np.round((c.o-p)@u/np.linalg.norm(c.o-p),2), (c.project(ctr)-off).astype(int))
  frame=np.zeros((332,332,3),np.uint8); frame[:im.shape[0],:im.shape[1]]=im;pics.append(frame)
 cv2.imwrite(f"dev/view{src}.png",np.concatenate(pics,axis=1)[:,:,::-1])
