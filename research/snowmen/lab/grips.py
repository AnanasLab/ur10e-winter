"""Recompose isolated failures from RGB estimates and replay their poses in Isaac."""
from vis import *
from bench import Lab,Env,make,R
from arm import *
from plan import Planner
from sorbonne_control.winter_layout import prop
from errors import entries
from bench import size

def cases():
 keys=['b/22/4','b/19/11','b/20/8','b/22/2','b/19/15','b/20/13','b/3/35','b/21/13','b/6/10']
 for rec in entries('b'):
    if rec['src'] not in keys:continue
    cams,lab=load(rec['src']);xy=[rec['x'],rec['y']]; f,c,r=min(lab,key=lambda t:np.linalg.norm(t[1][:2]-xy));a=c-r[:,2]*HEIGHT[f]
    p=min([u for u in detect(cams) if u and u.f==f],key=lambda t:np.linalg.norm(t.xy-xy));m=Planner().plan(p,[p],[])
    if m is None:continue
    spec=prop('head0',f,a*.001,np.array(size[f][:3])*.001,size[f][3]*.001,R.from_matrix(r))
    yield rec['src'],spec,m

def trial(lab,spec,m,theta,offset,depth):
 p=m.p; w=m.w;cr,rot=poses(m.q);r=rot[3]@rz(theta*DEG);t=rot[8]@rz(theta*DEG);c=p.c
 if offset is not None:
    z=tool(c+r[:,0]*offset,r,depth-edge(min(w,46)))
    b=tool(m.goal+t[:,0]*offset,t,depth-edge(min(w,46)))
 else:z=cr[3];b=cr[8]
 q=ik([z+Z*128,z+Z*42,z,z+Z*42,z+Z*128,b+Z*133,b+Z*35,b,b+Z*35,b+Z*133],[r]*5+[t]*5)
 if not np.all(np.isfinite(q)):return 'IK'
 lab.start([spec]);lab.jaw(w+19)
 def traj(k):lab.send('arm',q=k,t=times(np.vstack((lab.e.controller.x[:6],k))))
 traj(q[:3]);lab.jaw(39);gap=lab.e.observe()['gripper_width']*1000;traj(q[3:5]);l=lab.get(0)[0][2];traj(q[5:8]);lab.jaw(w+19);traj(q[8:]);lab.pause(.3)
 x,r=lab.get(0);th=round(np.arccos(r[2,2].clip(-1,1))/DEG)
 return f'{gap:.1f} lift{l:.0f} end{th} xy{np.linalg.norm(x[:2]-m.goal[:2]):.1f}'
if __name__=='__main__':
 allcases=list(cases());
 for key,spec,m in allcases:print('input',key,m)
 if len(sys.argv)>1:
    with Env(engine='isaac',quality='off') as e:
        l=Lab(e)
        for th,off,depth in [(0,None,0),(0,0,14),(0,0,10),(16,0,11),(-16,0,11)]:
            for k,s,m in allcases:
                try:print(k,th,off,depth,trial(l,s,m,th,off,depth))
                except Exception as ex:print(k,th,off,depth,str(ex)[:90])
