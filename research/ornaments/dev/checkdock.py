from hang import *
from magnets import *
import time
top=np.array([-.27,-.012,.596]); cups=list(sites(top)); P=np.array([1.96,-1.35,2.21,.34,2.78,1.19]);
for w in [.045,.065,.08,.095]:
 g=offset(w)+Z*.017; eye=cap(w,73,g);print(int(w*1000),"rest",blocked(rest,w,P,w),"reach",end=" ")
 for x in [.12,.28,.35,.42,.49,.56]:
  pick=grab(rest,np.array([x,.212,w/2]),AZ,.014);print("-" if not pick else (blocked(pick[0][0],w,P,w) or "ok"),end=" ")
 print()
 for i in [0,1,2,7,8,12,13]:
  t=time.monotonic();p=cups[i];r=contact(P,[(p,1.4)],top,w,eye); msg="na"
  if r:
   path=dock(P,*r,eye,w)
   if path is None:msg="bad"
   else:
    q=path[-1];msg="%d/%d "%(np.rad2deg(np.arctan2(*r[1][1::-1])),np.rad2deg(np.arccos(-r[2][2,2])))+(blocked(q,w+.025,rest,w+.025) or "ok")+" via "+(blocked(q,w+.025,P,w+.025) or "ok")
    if w==.065: print(" ",fk(np.linspace(P,q,6))[0][:,:,3].ravel().round(2))
  print(i,msg,round((time.monotonic()-t)*1e3,1))
