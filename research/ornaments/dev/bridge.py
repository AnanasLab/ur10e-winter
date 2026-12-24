from coupler import *
from hang import cap
w=.07
qs=np.array([[.15,-1.23,2.26,1.2,.37,4.02],[.13,-1.18,2.06,1.1,.37,.87],[-.04,-.9,2.28,1.04,.45,.66],[.12,-.78,1.95,1.36,.41,.83]])
for m in [[.75,-1.56,2.,.72,.69,2.6],[.6,-1.5,2.1,.7,.62,1.9],[.76,-1.44,2.21,.65,.82,1.73],[.92,-1.61,2.25,.78,.70,2.6]]:
 m=np.array(m);print(m, fk(m)[0][0,:,3].round(2),blocked(rest,w,m,w));
 for q in qs:
  print(" end",q[2],blocked(m,w,q,w),fk(np.linspace(m,q,4))[0][:,:,3].round(2).ravel())
print("pickup")
for b,f,q,v,g in pickups(rest,np.array([.36,.22,w/2]),AZ,.012):
 if b!=72:continue
 print(b,f,q[0].round(2),cap(w,b,g))
