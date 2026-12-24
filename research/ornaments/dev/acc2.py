from data import *
from vision import *
from motion import *

def inspect(p,d,a,w,flip,L):
 r=grasp(flip*np.cross(Z,d),-np.sin(a)*d-np.cos(a)*Z)
 pos=p-r@np.array([.001742,0,L]); q=ik(pos,r)
 s="";bad={}
 for i,u in enumerate(q):
  if np.isnan(u).any():s+="?";continue
  if not valid(u):s+="x";continue
  err=blocked(u,w,u,w)
  if err:bad[str(err)]=bad.get(str(err),0)+1
  s+="!" if err else "."
 return s,bad,q
rad=.035
for i,(r,h,n) in enumerate([(0.231,.128,7),(.184,.28,5),(.137,.432,4)]):
 for a0 in np.linspace(-.09,np.pi+.09,n):
  p=[-.272,-.012,h-rad-.008]+direction(a0)*r
  print("seat",i,"ang",round(np.degrees(a0)))
  for approach in [75,90]:
   ds=np.deg2rad(np.arange(-50,51,10))+a0
   s,bad,q=inspect(p,direction(ds),np.deg2rad(approach),.085,-1,-.012)
   print(approach,s,str(bad)[:185])
for p in [[.29,.17,rad],[.39,0,rad]]:
 for a in [54,60]:
  ds=np.arange(36)*np.pi/18
  print("pick",p,a,inspect(p,direction(ds),np.deg2rad(a),.070,-1,-.010)[:2])
