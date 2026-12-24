from data import *
from vision import *
from motion import *
rad=.035
for i,(r,h,n) in enumerate([(0.231,.128,7),(.184,.28,5),(.137,.432,4)]):
 for a0 in np.linspace(-.09,np.pi+.09,n):
  p=[-.272,-.012,h-rad-.008]+direction(a0)*r
  print("seat",i,"ang",round(np.degrees(a0)),end=" ")
  for approach in [48,55,60,65,70,75,80,85,90]:
   d=direction(np.deg2rad(np.arange(-57,58,3))+a0);a=np.deg2rad(approach)
   x=np.cross(Z,d)
   z=-np.cos(a)*Z-np.sin(a)*d
   rot=grasp(-x,z);pos=p-rot@np.array([.001742,0,-.013])
   q=ik(pos,rot); qa=ik(pos+.060*d-.008*Z,rot)
   hits=[]
   for j in np.nonzero(valid(q)&valid(qa))[0]:
    if safe([qa[j],q[j],q[j],qa[j]],[.07,.07,.092,.092]):hits.append(int(j*3-57))
   print("%d:%s"%(approach,",".join(str(k) for k in (min(hits),max(hits))) if hits else "-"),end=" ")
  print()
