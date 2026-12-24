from bench import *
from plan import *
from vision import Part
import contextlib
# Test differences in contact for varied yaw and error w.r.t. the detected centroid.
with Env(engine="isaac",quality="off") as e:
    lab=Lab(e);plan=Planner()
    for i,angle in enumerate([0,5,-4,12,17,-22,30,85,0,3,-7,15]):
        for f in ["pompom","hat","earmuffs","scarf"]:
            x,y=[(100,50),(-140,-65),(240,61),(-72,66)][i%4];u,v=[(-110,-90),(260,80),(-275,20),(175,15)][i%4]
            parts=[make("base",u,v)];z=44
            if f!="scarf":parts.append(make("scarf",u,v,44.1));z=86
            yaw=(42*i+38)%180;parts.append(make(f,x,y,phi=yaw));lab.start(parts)
            delta=rz(yaw*DEG)@np.array([.3,-.4 if i<8 else .8,0])
            b=Part("base",np.array([u+.23,v+.13,24.]),np.eye(3),0,1,4);p=Part(f,np.array([x,y,center[f]])+delta,rz((yaw+angle)*DEG),0,1,4)
            m=plan.plan(p,[p,b],[],b)
            if not m:continue
            q=m.q;w=m.w;ts,rs=poses(q);dr=rs[8]@rs[3].T;ax=rz(yaw*DEG).T@rs[3][:,0];err=np.arctan2(ax[1],ax[0])/DEG
            def run(j,k):lab.send("arm",q=q[j:k],t=times(q[j-1:k]))
            def measure():
                c,r=lab.get(-1);d=rz(yaw*DEG).T@dr.T;return np.round(d@(c-[u,v,z]),2),np.round((d@r)[:,2]*57.3,1)
            try:
                lab.jaw(w+19);run(1,4);lab.jaw(w-6.5);gap=e.observe()["gripper_width"]*1000;run(4,9);d,tilt=measure();lab.jaw(w+19);run(9,12);lab.pause(.3);rel,t=measure(); ok=np.linalg.norm(rel)<2
                print(f,angle,"OK" if ok else "FAIL",round(err%180,1),round(w,2),round(gap,2),d,tilt[:2],rel)
            except Exception as ex:print(ex)
