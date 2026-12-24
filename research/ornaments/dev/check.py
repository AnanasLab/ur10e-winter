from data import *
from vision import *
from spheres import *
for i in [17,23,26]:
 o,R,S=read(i);p=np.array([T[:3,3] for k,T in R.items() if k.startswith("ball")]); ev=list(map(evidence,cameras(o))); print(i)
 print("fraction",[round((im>0.15).mean(),2) for _,_,im,_ in ev]);print("gt",(p*1000).round(2));print("gtScore",score(ev,p).round(2));print("vote",(vote(ev)[:10]*1e3).round(2));
 for b,s in spheres(ev,.24):
  ds=np.linalg.norm(b-p,axis=1);k=ds.argmin();err=b-p[k];print(k,(b*1000).round(1),"err",(err*1000).round(1),"s",score(ev,b[None]).round(2))
