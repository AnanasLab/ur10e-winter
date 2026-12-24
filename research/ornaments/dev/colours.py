from data import *
from vision import *
for i in [17,19,21,24,28]:
 o,R,S=read(i);p=R["star"][:3,3]
 for c in cameras(o)[:3]:
  print(i,c.name[:3],end=" ")
  for z in np.arange(.01,.201,.015):
   x,t=c.crop(p+Z*z,3)
   if x.size: print("%3d%+4d"%(np.median(x[:,:,0]),np.median(x[:,:,0]*1.-x[:,:,2])),end="|")
  print()
