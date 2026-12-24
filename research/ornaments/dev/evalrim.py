import refine as r, inspect
from measure import *
import measure
import spheres as mod
cases=list(cases())
measure.cases=lambda:cases
for r.weight,low in [(1,.15),(.85,.165)]:
 src=inspect.getsource(spheres).replace('<.27 or','<'+str(low)+' or')
 exec(src,mod.__dict__)
 mod.score=r.alt
 print('weight',r.weight)
 tab={}
 def keep(ev,_):
  pred=mod.spheres(ev,.17)
  tab[len(tab)]=pred
  return pred
 measure.assess(fn=keep,limit=.285)
 for threshold in [.21,.245,.26,.285,.315,.35]:
  good=miss=er=bad=0;worst=[]
  for (name,o,ps),pred in zip(cases,tab.values()):
   used=set()
   for p,s in pred:
    if s<threshold:continue
    d=np.linalg.norm(ps[:,:2]-p[:2],axis=1);j=d.argmin();err=ps[j]-p
    if d[j]>.016 or j in used:
     bad+=1
     if len(worst)<5:worst.append((name,(p*1e3).round(1).tolist(),round(float(s),2)))
     continue
    used.add(j);good+=1;er+=int(abs(err[2])>.0017)
   miss+=len(ps)-len(used)
  print('threshold',threshold,good,'miss',miss,'wrong',er,'bad',bad,worst[:1]);
