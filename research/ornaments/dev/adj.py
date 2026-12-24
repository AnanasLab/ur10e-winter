from data import *
from vision import *
from motion import *
from magnets import *
for rad in [.034,.0225,.0475]:
 w=rad*2;v=w+.023;pt=np.array([.205,-.125,rad]);top=np.array([-.27,-.012,.596]);phi=2.79;theta=slant(rad); print("rad",rad)
 for i,p in enumerate(sites(top)):
  a0=np.arctan2(*(p-top)[1::-1]); print(i,"ang",round(np.degrees(a0)),end=" ")
  for f in [1,-1]:
   args=np.array([(b,a) for b in [75,70,65,60,55,50,45,80] for a in range(-48,49,6)])
   beta=np.deg2rad(args[:,:1]); alpha=np.pi-beta-theta;d=direction(np.deg2rad(args[:,1])+a0)
   x=np.cross(Z,d);z=-np.cos(beta)*Z-np.sin(beta)*d
   rot=grasp(-f*x,z); rot0=grasp(np.broadcast_to(np.cross(Z,direction(phi))*f,z.shape),-np.cos(alpha)*Z-np.sin(alpha)*direction(phi))
   g=offset(w)+Z*.021
   pos=p-rot@g-Z*(rad+.008);st=pt-rot0@g
   Q=ik(np.vstack([st,st+.130*Z,pos,pos+d*.070-.009*Z,pos+d*.15]),np.vstack([rot0,rot0,rot,rot,rot])).reshape(5,-1,6)
   hits=[]
   for j in np.nonzero(valid(Q).all(0))[0]:
    qb,ql,q,qa,qh=Q[:,j]
    if safe([ql,qb,qb,ql],[v,v,w,w]) and safe([qh,qa,q,q,qa,qh],[w,w,w,v,v,v]):
     hits.append((j,ql,qh,safe([ql,qh],[w,w])))
   hits.sort(key=lambda hit:(not hit[3],abs(args[hit[0],1])+.8*abs(66-args[hit[0],0])))
   if hits:
    j,ql,qh,straight=hits[0];print("f",f,len(hits),sum(t[3] for t in hits),"best",args[j],np.round(ql[[3,4,5]],1),np.round(qh[[3,4,5]],1),end=" ")
  print()
