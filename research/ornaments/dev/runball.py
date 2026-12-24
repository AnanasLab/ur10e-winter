from run import *
from ballagent import Ball
from motion import fk
from magnets import slant

def diff(a,b):return round(np.rad2deg((a-b+np.pi)%(2*np.pi)-np.pi),2)
def run(e,arg,ident):
    task=make("ornaments",int(arg)); e.reset(task.props());task.attach(e)
    e.capture_enabled=False; e.advance(1650); e.capture_enabled=True; e.advance(74)
    bot=Ball();start=time.monotonic();phase=None; tm=0;k=None;cup=None
    R=reference(e);top=R["leader"][:3,3]+[0,0,.596]
    print("\nscene",arg,"top",fmt(top),flush=True)
    balls=[b for b in R if b.startswith("ball")];cups=[b for b in R if b.startswith("noel")]
    while e.tick/125<float(os.getenv("LIMIT",420)):
        o=step(e); t=time.monotonic(); out=bot(o);dt=time.monotonic()-t;tm=max(tm,dt)
        if bot.phase!=phase or o["motion_blocked"] or isinstance(out,dict):
            phase=bot.phase;R=reference(e);tcp=inv@e.controller.frames["tcp"]
            if phase in ["lift0","take0"] or (phase=="dock0" and k==None):
                k=min(balls,key=lambda b:np.linalg.norm(R[b][:3,3]-bot.p));T=R[k]
                print("pick",k,"err",fmt(bot.p-T[:3,3]),"angle",diff(bot.a,np.arctan2(T[1,2],T[0,2])),"stage",fmt(bot.site),round(np.rad2deg(bot.az)),flush=True)
            if phase=="dock0" and hasattr(bot,"cup"):
                cup=min(cups,key=lambda b:np.linalg.norm(R[b][:3,3]-bot.cup));print("cup",cup,"err",fmt(bot.cup-R[cup][:3,3]),"angle",bot.beta,flush=True)
            if phase in ["seen","dock5","check"]:
                with open(A/f"data/{ident}-{arg}-{phase}.pkl","wb") as f: pickle.dump((o,R,(k,bot.w,bot.beta,bot.cup,tcp)),f,protocol=5)
            if k:
                T=R[k];obj=np.linalg.inv(tcp)@T;E=T[:3,3]+T[:3,2]*(bot.w/2+.00788); yaw=np.arctan2(T[1,2],T[0,2]);theta=np.arccos(-T[2,2]);
                extra=""
                if cup:
                    extra="eye "+str(fmt(E-R[cup][:3,3]))+" contact "+str(k in task.active)
                print(f"{o['time']:5.2f}",phase,round(o["gripper_width"]*1000,2),"xyz",fmt(T[:3,3]),"rot",round(np.degrees(yaw),1),round(np.degrees(theta),1),"rel",fmt(obj[:3,3]),fmt(obj[:3,2]),extra,e.controller.why,flush=True)
                if phase=="checked" or (phase=="dock0" and hasattr(bot,"recheck")):
                    p,a,r=bot.recheck;print("stage",arg,"err",fmt(T[:3,3]-bot.site),diff(yaw,bot.az),diff(theta,slant(bot.w/2)),"obs",fmt(p-T[:3,3]),diff(a,yaw),round(r,3),flush=True)
            else: print(f"{o['time']:5.2f}",phase,round(o["gripper_width"]*1000,2),e.controller.why,flush=True)
        if isinstance(out,dict):break
        e.capture_enabled=phase in ["scan","observe","seen","check","dock4","dock5","dock10","take7","lift15"];e.step(*out,elapsed=max(dt,.023))
    report=task.finish(e)
    print("result",arg,"wall",round(time.monotonic()-start,1),"sim",e.tick*.008,"slowest",round(tm,3),"points",report["score"],flush=True)

if __name__=="__main__":
  with Env(engine="isaac",quality="rtx-speed",camera_hz=int(os.getenv("CAM",3))) as e:
    for arg in sys.argv[2:]:run(e,arg,sys.argv[1])
