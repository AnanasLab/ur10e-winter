import numpy as np,time
from hang import *
from magnets import sites
from arch_trial import calc

def lowposes(top,idx,w,eye,profile,offsets):
 u=direction(np.deg2rad(np.arange(-10,50,2)))
 vals=np.array([(yaw,b,tilt) for b in [69,65,73,61,77,57] for yaw in range(-10,50,2) for tilt in offsets]);yaw,b,dt=vals.T; N=len(vals)
 pt=np.array(list(sites(top)))[idx];base=rest if idx==2 else INSPECT
 u=direction(np.deg2rad(yaw)); beta=np.deg2rad(b)[:,None]; R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
 end=pt-R@eye-Z*np.clip((.075-w)*.025,0,.00075)
 dist=np.array([.125,.064,.027,.006,0,0,.012,.05,.09,.125])[:,None]; z=np.array([0,-.008,-.009,-.008,-.005,0,-.002,-.004,-.003,0])[:,None]
 zz=z+np.array(profile)[:,None]*.001; fd=np.array([1.,.6,0,0,0,0,0,.4,.7,1]); phi=np.deg2rad(b[:,None]+dt[:,None]*fd)[...,None]
 R1=grasp(-np.cross(Z,np.broadcast_to(u[:,None],(N,len(dist),3))),-np.cos(phi)*Z-np.sin(phi)*u[:,None]);g=offset(w)+Z*.017
 pos=end[:,None]+dist*u[:,None]+zz*Z+(R[:,None]-R1)@g
 Q=ik(pos.reshape(-1,3),R1.reshape(-1,3,3)).reshape(N,-1,6)
 v=w+.025; passed=[]; available=valid(Q).all(1)&(np.max(abs(Q[:,:-1]-Q[:,1:]),(1,2))<1.6)
 for i in np.flatnonzero(available):
  q=Q[i];
  if safe([base,*q[:6],*q[5:],rest],[w]*7+[v]*6):passed.append(i)
 return vals[passed],Q[passed]

if __name__=='__main__':
 top=np.array([-.273,-.012,.596]); idx=0
 for w in [.045,.065,.075,.09,.095]:
  eye=cap(w,73,offset(w)+Z*.017)
  for profile in [[90,55,5,0,0,0,0,24,65,90],[80,48,3,0,0,0,0,24,65,90],[75,46,2,0,0,0,0,0,0,0]]:
   t=time.monotonic();vals,q=lowposes(top,idx,w,eye,profile,[-12,-8,-4,0,4,8]);print('width',w,profile[0],'ms',round(1000*(time.monotonic()-t)),'n',len(q),flush=True);
   for tilt in [-12,-8,-4,0,4,8]:
    good=vals[vals[:,2]==tilt];sub=good[abs(good[:,1]-69)<=8];
    if len(sub):print(tilt, '=>',[(int(b),int(min(u)),int(max(u))) for b in np.unique(sub[:,1]) if len(u:=sub[sub[:,1]==b,0])]);
   if len(vals):break
