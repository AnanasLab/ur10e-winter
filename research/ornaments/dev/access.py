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
  for flip in [-1,1]:
   for approach in [90,100,80]:
    ds=np.deg2rad(np.arange(-60,61,10))+a0
    s,bad,q=inspect(p,direction(ds),np.deg2rad(approach),.085,flip,-.012)
    print(" %2d %d %s"%(flip,approach,s),end=" ")
   print(np.round(q[len(ds)//2],2))
for p in [[.18,-.16,rad],[.29,.17,rad],[.54,-.17,rad],[.54,.15,rad],[.39,0,rad]]:
 for a in [30,45,53]:
  ds=np.arange(36)*np.pi/18
  print("pick",p,a,*(inspect(p,direction(ds),np.deg2rad(a),.070,flip,-.010)[0] for flip in [-1,1]))
