import sys,numpy as np,math,json,time
from pathlib import Path
sys.path.insert(0,'dev/larch')
from planner import *
from motion import TABLE, MIN, MAX, fk
from data import read
from collections import Counter

def scene(n):
 if int(n)>=500:
  ref={x['name']:INV@x['pose'] for x in json.load(open(f'runs/final-{n}/0/manifest.json'))['objects']}
 else:ref=read(n)[1]
 t=ref['star'];p=t[:3,3]+Z*.108;a=np.arctan2(t[1,0],t[0,0]);top=ref['leader'][:3,3]+.596*Z;cups=[(t[:3,3],.95) for k,t in ref.items() if k.startswith('noel')]
 return p,a,top,cups

def solve(p,a,top,cups,tilts=[24,33,18,42],yaw=(1.32,1.88,.94),bias=0,mode=0,show=0):
 args=np.array([(a+k*np.pi,b,f,h) for b in tilts for k in [0,1] for f in [1,-1] for h in yaw]);before,beta,flip,after=args.T
 path=np.array([p+Z*h for h in (.18,.070,0,.082,.22)]+[[p[0]*.78,.5*p[1]+.06,.53],[.105,.075,.704],[-.045,.04,.80],top+[.042,.016,.205],top+.19*Z,top+.158*Z,top+.115*Z,top+.255*Z])
 delta=(after-before+np.pi)%(2*np.pi)-np.pi
 tilt=np.deg2rad(beta)[:,None,None];u=before[:,None]+delta[:,None]*np.array([0]*5+[.23,.56,.82]+[1]*5)
 if mode==1:
  tilt=tilt+(np.deg2rad(28)-tilt)*np.array([0,0,0,0,0,.4,.7,1,1,1,1,1,1])[None,:,None]
 if mode==2:
  tilt=tilt+np.deg2rad(bias)*np.array([1]*5+[.6,.3,0]+[0]*5)[None,:,None]
 if mode==3:
  path[0]+=np.array([0,bias,.02]);path[4]+=np.array([0,bias,.02])
 if mode==4:
  path[0]+=np.array([-.05,bias,.02]);path[4]+=np.array([-.05,bias,.02])
 d=direction(u);r=grasp(np.cross(Z,d)*flip[:,None,None],-np.cos(tilt)*Z-np.sin(tilt)*d)
 g=path-r@offset(.03);Q=ik(g.reshape(-1,3),r.reshape(-1,3,3)).reshape(len(args),-1,6)
 dist=np.abs(np.diff(Q,axis=1)).max(-1);scores=dist.sum(1)+np.abs(Q[:,0]-rest).max(1)+abs(beta-27)*.017+.3*abs(delta)
 if cups:scores+=24*np.maximum(0.478-cable_distance(Q[:,2],[p for p,_ in cups]),0)
 valid1=valid(Q);good=valid1.all(1)&(dist.max(1)<2.2);cod=Counter();opts=[];u0=None
 for i in np.argsort(scores):
  u=Q[i]
  if not good[i]:continue
  q=np.vstack((rest,u[:3],u[2],u[3:12],u[11],u[12],rest));widths=[.064]*4+[.029]*10+[.067]*3
  for j,(xx,yy,zz,ww) in enumerate(zip(q,widths,q[1:],widths[1:])):
   bad=blocked(xx,yy,zz,ww)
   if bad:cod[(j,bad)]+=1;break
  else:
   opts.append((i,args[i],scores[i],q));
   if u0 is None:u0=u
   if len(opts)>=5: break
 if show:
  print('mode',mode,bias,'# ikok',good.sum(),'first stages',Counter(np.argmax(~valid1,axis=1)[~valid1.all(1)]),'#bad',cod,'#plans',len(opts),'best',opts[0][1].round(2) if opts else '-')
  if show>1:
   print('lo hi',MIN[:6].round(2),MAX[:6].round(2));
   for i in range(0,len(Q),len(yaw)):
    x=Q[i];print(i,args[i][:3].round(2),'bad',np.where(~valid1[i])[0],'by',np.where(~((x>MIN[:6])&(x<MAX[:6])))[1],'qpick',x[2].round(2));
 return opts,Q,good

if __name__=='__main__':
 s=scene(514);solve(*s,show=2)
 for i in range(5,76,10):solve(*s,tilts=[i,i+5],show=1)
 for k in (.04,.09,.13):solve(*s,bias=k,mode=3,show=1)
