from data import *
from vision import *
from spheres import *
import time
allgood=[];false=[];n=0
for i in range(17,29):
 o,R,S=read(i);p=np.array([T[:3,3] for k,T in R.items() if k.startswith("ball")]); n+=len(p)
 ev=[];t=[time.monotonic()]
 for c in cameras(o):
  ev.append(evidence(c));t.append(time.monotonic())
 pred=spheres(ev,.24);t.append(time.monotonic());print(i,"ms",np.round(np.diff(t)*1000,1),len(p)," ",end="")
 keys=[]
 for b,s in pred:
  ds=np.linalg.norm(b-p,axis=1);k=ds.argmin();err=b-p[k]
  if ds[k]<.006:keys.append(k);allgood.append([s,*err*1000]);print("%d:%.2f/%.1f"%(k,s,1000*ds[k]),end=" ")
  else:false.append(s); print("bad:%.2f"%s,end=" ")
 print("miss",set(range(len(p)))-set(keys))
print("found",len(allgood),n,"false",false)
print(np.round(np.percentile(np.abs(allgood),[0,25,50,80,95,100],0),3));print(np.mean(allgood,axis=0))
