from data import *
from vision import *
from spheres import *
from motion import rest
import time

def cases():
 for pat in ['??','cones-*','berries-*','fir-*','sprig-*']:
  for f in sorted((A/'data').glob(pat+'.pkl')):
   if 'seen' in f.stem: continue
   o,R,S=read(f.stem)
   if np.linalg.norm(o['q']-rest)>.016:continue
   p=np.array([T[:3,3] for k,T in R.items() if k.startswith('ball') and T[0,3]>.005 and T[2,3]<.049]);
   if len(p):yield f.stem,o,p

def assess(fn=spheres,limit=.415):
 stats=[];errors=[];t=[];n=0;bad=[];miss=[];conf=[]
 for name,o,ps in cases():
  n+=len(ps);t0=time.monotonic();ev=[evidence(c) for c in cameras(o)];t1=time.monotonic();pred=fn(ev,.275);t.append([t1-t0,time.monotonic()-t1]); used=set()
  for p,s in pred:
   d=np.linalg.norm(ps[:,:2]-p[:2],axis=1);j=d.argmin();err=ps[j]-p
   row=(name,(p*1e3).round(1).tolist(),(ps[j]*1e3).round(1).tolist(),round(float(s),2))
   if s>limit:
    if d[j]>.016 or j in used:bad.append(row);continue
    used.add(j);stats.append([s,*err*1e3]);
    if abs(err[2])>.0017:errors.append(row)
  for i,q in enumerate(ps):
   if i in used:continue
   ss=float(score(ev,q[None]).sum());mv=max([v for p,v in pred if np.linalg.norm(p-q)<.009]+[0]);miss.append([name,(q*1e3).round(1).tolist(),round(ss,2),round(float(mv),2)])
 print(len(t),'frames','balls',n,'found',len(stats),'wrong radius',len(errors),'bad',len(bad),'miss',len(miss),'times ms',np.round(np.percentile(t,[50,99,100],axis=0)*1e3,1).tolist());print('location error',np.percentile(np.abs(stats),[50,90,95,98,100],0).round(2).tolist());
 for entries in [errors,bad,miss]:print(*entries[:20],sep='\n');print()
if __name__=='__main__':assess()
