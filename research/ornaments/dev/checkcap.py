from data import *
from vision import *
for i in [17,22,23]:
 o,R,S=read(i); rig=cameras(o)
 for k,T in R.items():
  if not (k.startswith("ball") or k.startswith("noel")):continue
  pole=T[:3,2]; p=T[:3,3]+pole*((S[k] if k.startswith("ball") else 0)+.0045)
  print(i,k, (p*1000).round().astype(int), round(np.rad2deg(np.arctan2(*pole[1::-1]))) if k.startswith("ball") else " ",end=" ")
  for c in rig:
   x,off=c.crop(p,3)
   if not x.size: print(" - ",end=" ");continue
   r,g,b=cv2.split(x*1.);j=(r-g-b*.5).argmax(); print("%3d(%3d%3d%3d)"%((c.o-p)@pole*100/np.linalg.norm(c.o-p),*x.reshape(-1,3)[j]),end=" ")
  print()
