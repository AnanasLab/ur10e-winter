from data import *
from vision import *
from motion import *
from magnets import *
from spheres import *

def feasible(beta,r,flip):
 cand=np.array([[x,y,a] for x in np.arange(.06,.63,.055) for y in np.arange(-.23,.246,.059) for a in range(-170,186,10)])
 w=r*2;alpha=np.pi-np.deg2rad(beta)-slant(r); d=direction(np.deg2rad(cand[:,2]))
 z=-np.cos(alpha)*Z-np.sin(alpha)*d
 rot=grasp(np.cross(Z,d)*flip,z)
 pp=cand*[1,1,0]+Z*r-rot@(offset(w)+Z*.021)
 q=ik(pp,rot);q1=ik(pp+.072*Z,rot);q2=ik(pp+.152*Z,rot)
 v=(valid(q)&valid(q1)&valid(q2))
 hits=np.zeros(len(q),bool)
 for j in np.nonzero(v)[0]:
  hits[j]=safe([q1[j],q[j],q[j],q1[j],q2[j]],[w+.021,w+.021,w,w,w])
 return cand,hits,q2

allh=[];allq=[]
for beta,r in [(60,.04),(70,.03),(70,.04),(75,.045),(65,.0475),(60,.025),(75,.0225)]:
 cand,h,q=feasible(beta,r,1); allh.append(h);allq.append(q);print(beta,r,h.sum());print([(int(a),int(np.sum((cand[:,2]==a)&h))) for a in np.unique(cand[:,2]) if np.sum((cand[:,2]==a)&h)>0],flush=True)
score=np.sum(allh,0);print(score.max(),(score==score.max()).sum());
for j in np.argsort(-score)[:40]:print(np.round(cand[j],3),score[j],np.round(allq[2][j],2))
