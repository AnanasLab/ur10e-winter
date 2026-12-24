from coupler import *
for w in [.065,.095]:
 p=np.array([.35,.22,w/2]); top=np.array([-.27,-.012,.596]); cups=[(p,1.3) for p in sites(top)];opts=list(pickups(rest,p,AZ,.025));g=opts[0][-1]
 for b,f,q,v,_ in opts:
  print("width",w,"b",b*f,"q",q[0].round(2));
  for i in [0,1,7,8,9,10,12,13,14]:
   cup,c=cups[i];phi=np.arctan2(*(cup-top)[1::-1]);dd=np.deg2rad(np.arange(-54,55,6)); d=direction(phi+dd);beta=np.deg2rad(b);R=grasp(-f*np.cross(Z,d),-np.cos(beta)*Z-np.sin(beta)*d);end=cup-R@g-Z*(w/2+.0084)
   qs=ik(end,R); qh=ik(end+d*.125,R)
   good=valid(qs)&valid(qh); ss="";bad={};idx=None
   for j in range(len(qs)):
    if not good[j]:ss+="*";continue
    e,h=qs[j],qh[j]
    if blocked(e,w,e,w+.022) or blocked(h,w+.022,e,w+.022):ss+="x";continue
    k=blocked(q[0],w,h,w);bad[k]=bad.get(k,0)+1;ss+="b" if k else ".";idx=j
   if idx is not None:print(i,ss,qh[idx].round(2),bad)
