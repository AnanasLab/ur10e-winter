from capture import *
sys.path.insert(0,str(A/os.getenv("AGENT_SOURCE","code")))
from agent import Player
from sorbonne_control.environment import due
from rig import profile,extrinsics
from sorbonne_control.control import poses
from scipy.spatial.transform import Rotation

cfg=profile()
def step(e):
    obs=e.observe()
    stamp=e.latest[0]; obs.update(frames={k:dict(K=cfg[k]["K"],T_base_camera=extrinsics(obs["q_image"],k),capture=stamp*.008) for k in obs["images"]},tick=e.tick)
    return obs

fmt=lambda x:np.round(x*1000,1).tolist()
def run(e,arg,ident):
    task=make("ornaments",int(arg)); e.reset(task.props());task.attach(e)
    bot=Player(); start=time.monotonic();phase=None; tm=0
    R=reference(e);top=R["leader"][:3,3]+[0,0,.596];P=R["star"];p=P[:3,3]+np.array([0,0,.108]);a=np.arctan2(P[1,0],P[0,0])
    print("\nscene",arg,"star",fmt(p),round(a%np.pi,3),"top",fmt(top),flush=True)
    while e.tick/125<float(os.getenv("LIMIT",420)):
        o=step(e); t=time.monotonic(); out=bot(o);dt=time.monotonic()-t;tm=max(tm,dt)
        if bot.phase!=phase or o["motion_blocked"] or isinstance(out,dict):
            phase=bot.phase;R=reference(e);T=R["star"];tcp=inv@e.controller.frames["tcp"];obj=np.linalg.inv(tcp)@T
            if phase=="observe" and bot.note:
                x,y,z=bot.note;print("obs error",fmt(x-p),round((y-a+np.pi/2)%np.pi-np.pi/2,4),fmt(z-top));bot.note=None
            if phase.startswith("star") or phase in ["observe","done"]:
                print(f"{o['time']:5.2f}",phase,round(o["gripper_width"]*1000,2),"xyz",fmt(T[:3,3]),"up",fmt(T[:3,2]),"rel",fmt(obj[:3,3]),fmt(obj[:3,2]),"err",e.controller.why,flush=True)
            else: print(f"{o['time']:5.2f}",phase,round(o["gripper_width"]*1000,2),e.controller.why,flush=True)
        if isinstance(out,dict):break
        e.step(*out,elapsed=max(dt,.023))
    report=task.finish(e)
    print("result",arg,"wall",round(time.monotonic()-start,1),"sim",e.tick*.008,"slowest",round(tm,3),report,flush=True)

if __name__=="__main__":
  with Env(engine="isaac",quality="rtx-speed",camera_hz=int(os.getenv("CAM",3))) as e:
    for arg in sys.argv[2:]:run(e,arg,sys.argv[1])
