from hang import *
from magnets import sites
import time,ast
for line in open("logs/staging.log"):
 if line.startswith("scene"):idx=int(line.split()[1]);continue
 if not line.startswith("snaps"):continue
 tracks=np.array(ast.literal_eval(line.split(" tracks ")[1])); print(idx,end=" ")
 for x,y,r,s,a in tracks:
  p=np.array([x,y,.0025*round(r/.0025)]);w=2*p[2];v=min(.14,w+max(.021,2*s+.012));g=offset(w)+Z*.017
  d=direction(AZ);R=grasp(-np.cross(Z,d),-Z);pos=p-R@g+np.array([.155,.052,.018,0])[:,None]*Z; q=ik(pos,R)
  other=[u[:3] for u in tracks if u[0]!=x];h=clearance(p,other); k=station(p,other);j=clearance(k,other,d)
  bad="" if valid(q).all() else "limit"
  if not bad:bad=blocked(q[-1],v,q[-1],w) or blocked(rest,v,q[0],v) or next((blocked(a,v,b,v) for a,b in zip(q,q[1:]) if blocked(a,v,b,v)),"")
  if not bad:bad="OK" if grab(rest,p,AZ,s,True) is not None else "OTHER"
  print("%d,%d=%.8s/%d,%d"%(x*1000,y*1000,bad,h*1000,j*1000),end=" ")
 print()
print("grab station feasibility")
for w in [.045,.055,.065,.075,.085,.095]:
 for y in [.16,.203,.224]:
  print(round(w*1000),round(y*1e3),end=" ")
  for x in np.arange(.1,.601,.04):
   p=np.array([x,y,w/2]);k=grab(rest,p,AZ,.016,True);j=grab(rest,p,AZ,.016);print(("v" if k else "-")+(str(j[-1]) if j else "--"),end=" ")
  print()
