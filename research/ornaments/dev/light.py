from run import *
from motion import *
from magnets import direction,slant
from sorbonne_control.winter_layout import generate
from sorbonne.model import table_pose
D=direction(-1.499)
P=np.array([.274,.027,0])

def run(e,w,tilt,depth,pad=21):
 r=w/2
 p=P+r*Z
 prop=generate("ornaments",1,diameter=int(round(w*1000)),count=3)[2]
 normal=D*np.sin(slant(r))-Z*np.cos(slant(r));axis=np.cross(Z,D)
 rot=grasp(axis,normal);T=table_pose().copy(); T[:3,:3]=T[:3,:3]@rot; T[:3,3]+=table_pose()[:3,:3]@(p+.0001*Z)
 prop["pose"]=T.tolist()
 e.reset([generate("ornaments",1)[0],prop]);be=e.scene.backend
 v=w+.025;rot=grasp(axis,-D*np.sin(np.deg2rad(tilt))-Z*np.cos(np.deg2rad(tilt)))
 g=offset(w)+Z*pad*.001
 steps=[(0,.15,v),(0,.03,v),(0,0,v),(0,0,0),(0,-depth*.001,0),(.42,-depth*.001,0),(.85,-depth*.001,0),(1.2,-depth*.001,0),(1.2,.15,0)]
 q=ik(np.array([p+dz*Z-dist*r*D-rot@g for dist,dz,b in steps]),rot)
 if not safe([rest,*q],[v,v,v,v]+[w]*6): print("skip",w,tilt,depth,flush=True);return
 print("case",w,tilt,force,"expect",np.round(np.degrees(slant(r))+tilt+np.rad2deg([0,.42,.85,1.2]),1),flush=True)
 for i,(target_q,(_,_,b)) in enumerate(zip(q,steps)):
    if 3<=i<=7:b=w-.001*force
    e.set_target(target_q,b)
    for _ in range(84):
        e.advance(6);o=e.observe()
        if o["motion_blocked"]: print("blocked",e.controller.why);return
        if np.max(abs(o["q"]-target_q))<.0005 and np.max(abs(o["dq"]))<.0003 and (i not in (0,3,7) or _>19):break
    if i<3:continue
    tcp=inv@e.controller.frames["tcp"];Tb=reference(e)["ball0"];Te=np.linalg.inv(tcp)@Tb;pe=Te[:3,3]-g;u=Te[:3,2]
    print(i,round(o["gripper_width"]*1000,1),fmt(pe),round(np.rad2deg(np.arctan2(-u[1],u[2])),1),fmt(u),"N",np.round(list(e.scene.pad_loads.values()),1),flush=True)
    if o["gripper_width"]<w-.005:return
with Env(engine="isaac",quality="off") as e:
 for w in [.065,.045,.085]:
  for force in [.22,.32,.40,.50,.65]:run(e,w,10,.5)
