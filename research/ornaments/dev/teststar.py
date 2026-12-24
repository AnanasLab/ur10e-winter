from data import *
from vision import *
import time
for i in range(17,29):
 o,R,S=read(i); P=R["star"];p=P[:3,3]; a=np.arctan2(P[1,0],P[0,0])%np.pi;top=R["leader"][:3,3]+Z*.596
 views=cameras(o);t=time.monotonic();pin=crown(views);t1=time.monotonic();x,s=star_heat(views);t2=time.monotonic();q=x[np.argmax(s)]
 maps=star_maps(views,q);t3=time.monotonic()
 def step(q,w,da,ds,d):
  g=grid(w,w,ds); a=np.arange(-da,da+d/2,d); poses=(q+g[:,None]+a[:,None]*Z).reshape(-1,3)
  s=star_score(maps,poses,ds>.003)
  return poses[s.argmax()]
 b=step(q,.02,1.55,.01,.15);c=step(b,.01,.24,.005,.08);d=step(c,.005,.12,.0025,.04);e=step(d,.002,.04,.001,.02)
 t4=time.monotonic()
 f=lambda b:np.rint((b-p)[:2]*1000).astype(int).tolist()+[round(np.rad2deg((b[2]-a+np.pi/2)%np.pi-np.pi/2))]
 print(i,"pin",(pin-top).round(4)[:2],"heat",f(q),f(b),f(c),f(d),f(e),"ms",(np.diff([t,t1,t2,t3,t4])*1000).round(1))
