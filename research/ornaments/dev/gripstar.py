import sys
sys.path.insert(0,'dev/fir_sync')
from planner import *
from scenarios import make
from motion import MIN, MAX, fk
from collections import Counter

def scene(i):
 cfg=make('ornaments',i).props();s=next(t for t in cfg if t['name']=='star');p=INV@np.asarray(s['pose']);x,y,z=p[:3,3];a=np.arctan2(p[1,0],p[0,0])%np.pi
 return np.array([x,y,.108]),a,np.array([-.27,-.012,.596]),[]

def check(p,a,cc,zz):
 b=np.deg2rad(np.arange(-79,80,2))[:,None];d=direction(a)
 o=p+cc*d+zz*Z; ps=np.broadcast_to(np.cross(Z,d),(len(b),3));approach=-np.cos(b)*Z-np.sin(b)*d
 result=[]
 for spin in [1,-1]:
  r=grasp(ps*spin,approach);q=ik(o-r@offset(.03),r);good=valid(q);clear=np.array([v and not blocked(t,.064,t,.029) for t,v in zip(q,good)])
  result.append([len(q),np.sum(np.isnan(q[:,0])),good.sum(),clear.sum(),[int(x) for x in np.round(np.rad2deg(b[clear,0][::4]))]])
 return result
if __name__=='__main__':
 for i in [514,1237,1244,1282]:
  p,a,*_=scene(i)
  for cc,zz in [(0,0),(-.024,.012),(-.025,-.02),(.020,.01),(0,-.018)]:
    arr=check(p,a,cc,zz);print(i,cc,zz,'n/nan/valid/free/beta','|'.join(' '.join(map(str,u)) for u in arr))
