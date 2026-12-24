from check_next import *
from collections import Counter
from motion import check

def try_stages(cup,top,w,eye):
 c=Counter(); vv=[];v=w+.025
 for _,x,y,z,yaw,b,_,__ in candidates([(cup,1.2)],top,w,False):
  u=direction(np.deg2rad(yaw)); beta=np.deg2rad(b);R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
  end=cup-R@eye-Z*np.clip((.075-w)*.025,0,.00075);q,h=ik(np.vstack([end,end+u*.125]),R); g=offset(w)+Z*.017
  path=dock(INSPECT,end,u,u,R,w); real=path is not None and not blocked(path[-1],v,rest,v)
  if real:vv.append((yaw,b))
  row='bad' if not valid([h,q]).all() else blocked(q,w,q,v) or blocked(h,v,q,v) or blocked(INSPECT,w,h,w) or ('' if real else 'dock failed')
  if real and row: print('false reject',yaw,b,row)
  c[row]+=1
 print('size',w,len(vv),vv[:4],c.most_common(5))
top=np.array([-.27,-.012,.596]);c=list(sites(top))[1]
for w in [.075,.085,.095]:try_stages(c,top,w,cap(w,73,offset(w)+Z*.017))
