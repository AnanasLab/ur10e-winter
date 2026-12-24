import time, numpy as np
import hang
from hang import rest,grab,AZ,stations,drop
from collections import Counter

for x,y,s,h in [(.555,.121,.016,.08),(.575,.12,.021,.08),(.384,.126,.024,.095),(.605,-.07,.007,.095),(.119,.243,.012,.045),(.10,-.04,.015,.09),(.15,.06,.02,.085),(.055,.108,.02,.085),(.192,.027,.02,.075),(.075,-.188,.013,.075),(.275,-.175,.017,.095)]:
 p=np.array([x,y,h/2]); print('point',np.rint(p*1000).astype(int).tolist());
 for T in (False,True):
  b=hang.blocked;safe=hang.safe;calls=[]
  def func(fn):
   def run(*a,**kw):
    t=time.monotonic();z=fn(*a,**kw); calls.append((str(z),round(1e3*(time.monotonic()-t),1)));return z
   return run
  hang.blocked=func(b);hang.safe=func(safe); t=time.monotonic();k=grab(rest,p,AZ,s,T);lat=time.monotonic()-t; hang.blocked=b;hang.safe=safe
  print('  direct' if not T else '  move', round(lat*1000,1), k is not None, len(calls), Counter(v[0] for v in calls), max([s for _,s in calls],default=0), end=' ')
  if T and k:
   for put in list(stations(p,[],k))[:4]:
    landing=drop(put,h,k);ret=grab(rest,put,AZ,.013);print('>',[round(v*1000) for v in put[:2]],int(landing is not None),int(ret is not None),end=' ')
  print('')
