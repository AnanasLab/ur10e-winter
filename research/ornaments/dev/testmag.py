from data import *
from vision import *
from magnets import *
import time
allp=[];allc=[];n=0;bad=0; total=0
for i in range(17,29):
 o,R,S=read(i); rig=cameras(o); top=crown(rig); cands=np.array([T[:3,3] for k,T in R.items() if k.startswith("noel")]);total+=len(cands)
 t=time.monotonic();cups=sockets(rig,top);cost=time.monotonic()-t;print(i,"sockets",len(cups),len(cands),round(cost,3),end=" ")
 for p,s in cups:
  k=np.linalg.norm(cands-p,axis=1).argmin();v=p-cands[k]
  if np.linalg.norm(v)>.022:bad+=1;print("FP",p.round(3),round(s,2),end=" ");continue
  allc.append([s,*v*1e3]);print("%d:%.1f/%.1f"%(k,s,np.linalg.norm(v)*1e3),end=" ")
 print("\n pole",end=" ");t=time.monotonic()
 for k,T in R.items():
  if not k.startswith("ball"):continue
  p=T[:3,3]; a=np.arctan2(*T[1::-1,2]); phi,s,dist=pole(rig,p);delta=np.rad2deg((phi-a+np.pi)%(2*np.pi)-np.pi);j=round(a*90/np.pi)%180
  allp.append([s,delta,dist[j]]);print("%s:%.2f/%d"%(k[-1],s,round(delta)),end=" ")
 print(round(time.monotonic()-t,3))
print("true",len(allc),total,"bad",bad,"mean",np.mean(allc,0),"dev",np.std(allc,0))
for m in [0,.15,.25,.35,.45,.6]:
 t=np.array([abs(v[1]) for v in allp if v[0]>=m]);print("pole",m,len(t),sum(t<6),np.percentile(t,[25,50,80,95]))
