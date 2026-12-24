from hang import *
from magnets import *
from time import monotonic

def opts(p,w,a,bs,flips):
    rad=w/2;v=min(.14,w+.044);g=offset(w)+Z*.017
    ar,b,f=np.array([(x,b,f) for b in bs for x in a for f in flips]).T;d=direction(ar);alpha=np.deg2rad(b)[:,None]
    R=grasp(f[:,None]*np.cross(Z,d),-np.cos(alpha)*Z-np.sin(alpha)*d)
    Q=ik(((p-R@g)[:,None]+np.array([.155,.052,.018,0])[:,None]*Z).reshape(-1,3),np.repeat(R,4,0)).reshape(-1,4,6)
    for i in np.flatnonzero(valid(Q).all(1)):
        q=Q[i]
        if abs(q[0,5]-q[-1,5])>.9 or blocked(q[-1],v,q[-1],w):continue
        if not safe([*q,q[-1],*q[-2::-1]],[v]*4+[w]*4):continue
        if blocked(rest,v,q[0],v):continue
        yield np.rad2deg(ar[i]),b[i],f[i],q
if __name__=='__main__':
 for w in [.055,.08]:
  print('width',w)
  for x,y in [[.112,.225],[.235,.19],[.595,.13],[.616,.066],[.093,-.206],[.355,-.22],[.515,-.17],[.57,-.19],[.614,-.22],[.27,-.206],[.19,-.23]]:
   p=np.array([x,y,w/2]);valids=list(opts(p,w,AZ+np.deg2rad(np.arange(-15,16,5)),[0,10,15,20,25,30,35,40,45,50,55,60,65],[-1,1]));
   print(x,y,[(int(t),int(b),int(f)) for t,b,f,q in valids[:2]],'tilts',sorted(set(int(b) for _,b,_,_ in valids)))
