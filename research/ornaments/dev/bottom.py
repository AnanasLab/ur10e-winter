from alt import *
from collections import Counter
w=.055; top=np.array([-.27,-.012,.596]);eye=cap(w,73,offset(w)+Z*.017)
for i in [3,4,5,6]:
 cup=list(sites(top))[i];alpha=bearing(cup,top)
 yaws,betas,rolls=np.mgrid[-100:101:5,45:91:5,-20:21:10].reshape(3,-1)
 u=direction(np.deg2rad(yaws+alpha));b=np.deg2rad(betas)[:,None]
 R=grasp(-np.cross(Z,u),-np.cos(b)*Z-np.sin(b)*u)@Rotation.from_rotvec(np.deg2rad(rolls)[:,None]*Z).as_matrix();p=cup-R@eye-Z*.00075
 print(i,cup,'alpha',alpha)
 for k in [0,2,1,3,4,5,6,7]:
  q=alt(p,R,k); good=valid(q); c=abs(yaws)*.7+abs(betas-70)+abs(rolls);fails=Counter();ok=[]
  for j in np.argsort(c):
   if not good[j]:continue
   err=blocked(q[j],w,q[j],w+.021)
   if err:fails[err]+=1
   else:ok.append(j)
   if len(ok)>=8:break
  if sum(good):print(k,'valid',sum(good),len(ok),'fails',fails.most_common(2), [(round(alpha+yaws[t]),int(betas[t]),int(rolls[t])) for t in ok[:3]])
