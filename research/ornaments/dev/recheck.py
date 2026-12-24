from run import *
from motion import fk
from magnets import sites

def run(e,arg,ident):
    task=make("ornaments",int(arg)); e.reset(task.props());task.attach(e)
    bot=Player();start=time.monotonic();phase=None; tm=0;k=None;cup=None;attempt=0; grab=0
    R=reference(e);top=R["leader"][:3,3]+[0,0,.596];sites3=np.array(list(sites(top)))
    index=lambda p:int(np.argmin(np.linalg.norm(sites3-p,axis=1)))
    balls=[b for b in R if b.startswith("ball")];cups=[b for b in R if b.startswith("noel")]
    print("\nscene",arg,"top",fmt(top),"n",len(balls),"cups",sorted([index(R[b][:3,3]) for b in cups]),flush=True)
    star0=R['star'][:3,3].copy(); shift=0; verify=[]; seen=[]; last=''; tested=False
    checks=0
    while e.tick/125<float(os.getenv("LIMIT",420)):
        o=step(e); t=time.monotonic(); out=bot(o);dt=time.monotonic()-t;tm=max(tm,dt)
        if dt>.135:print("latency",round(dt,3),phase,"->",bot.phase,flush=True)
        if bot.phase!=phase or o["motion_blocked"] or isinstance(out,dict):
            phase=bot.phase;R=reference(e);tcp=inv@e.controller.frames["tcp"]
            if bot.phase=="observe" and not tested:
                shift=max(shift,np.linalg.norm(R['star'][:3,3]-star0))
            if phase in ('check','starcheck') and phase!=last:
                print('visual',phase,k,'scores',np.round(bot.scores,2).tolist(),'contact',list(task.active),'available',[(index(pt),round(score,2)) for pt,score in bot.cups],flush=True)
                verify.append((k if phase=='check' else 'star',bool(min(bot.scores)>.31), (k if phase=='check' else 'star') in task.active))
            if phase=='star0' and not tested:
                tested=True;print('star route',fmt(fk(out[0])[0][0,:,3]),flush=True)
            if phase=='seen':seen.append(k)
            last=phase
            if phase in ["lift0","take0"]:
                k=min(balls,key=lambda b:np.linalg.norm(R[b][:3,3]-bot.p));T=R[k];cup=None
                print("pick",k,"err",fmt(bot.p-T[:3,3]),"rot",round(np.degrees(np.arctan2(T[1,2],T[0,2])),1),"site",fmt(bot.site),flush=True)
                if phase=="take0":attempt+=1
                grab+=1
            if phase=="dock0":
                cup=min(cups,key=lambda b:np.linalg.norm(R[b][:3,3]-bot.cup));print("cup",index(bot.cup),"err",fmt(bot.cup-R[cup][:3,3]),"angle",bot.beta,flush=True)
            if phase in os.getenv("SAVE","seen,check").split(",") and not isinstance(out,dict):
                path=A/f"data/{ident}-{arg}-{attempt}-{phase}.pkl"
                with open(path,"wb") as f:pickle.dump((o,R,(k,getattr(bot,"w",None),getattr(bot,"beta",None),getattr(bot,"cup",None),tcp)),f,protocol=5)
            extra=""
            if k and phase not in ["observe","plan"]:
                T=R[k];obj=np.linalg.inv(tcp)@T;E=T[:3,3]+T[:3,2]*(bot.w/2+.00788); yaw=np.arctan2(T[1,2],T[0,2]);theta=np.arccos(-T[2,2]);
                extra="xyz "+str(fmt(T[:3,3]))+" rot %.1f %.1f"%(np.degrees(yaw),np.degrees(theta))+" rel "+str(fmt(obj[:3,3]))+" "+str(fmt(obj[:3,2]))
                if cup:extra+=" eye "+str(fmt(E-R[cup][:3,3]))+" contact "+str(k in task.active)
            else:extra="active "+str(list(task.active))
            print("%.2f"%o["time"],phase,round(o["gripper_width"]*1000,2),extra,e.controller.why,flush=True)
        if phase=='check' and len(verify)>0 and sum(k!='star' for k,v,c in verify)>=int(os.getenv('CHECKS',99)):
            break
        if isinstance(out,dict) or grab>=int(os.getenv("STOP",99)):break
        if phase in ('dock0','dock1','dock2','dock3'):
            from sorbonne_control.scoring import active_pairs
            contacts=[pair for pair in active_pairs(e.scene.truth) if k in pair and not any('pad' in c for c in pair)]
            if contacts:print('object contact',phase,contacts[:6],flush=True)
        if bot.phase=="observe" and not tested:
            shift=max(shift,np.linalg.norm(reference(e)['star'][:3,3]-star0))
        e.capture_enabled=phase in ["scan","observe","seen","check","starcheck","notice","inspect","home","sample","wait","dock0","dock1","dock10","take7","lift15","measure"];e.step(*out,elapsed=max(dt,.023))
    report=task.finish(e)
    print('summary',arg,'rear',None if tested else 'none','star_motion_mm_if_skipped',round(1000*shift,2),'lifted',seen,'verdicts',verify,flush=True)
    print("result",arg,"wall",round(time.monotonic()-start,1),"sim",e.tick*.008,"slowest",round(tm,3),"points",report["score"],report["maximum"],report["completed_s"],flush=True)

if __name__=="__main__":
  with Env(engine="isaac",quality="rtx-speed",camera_hz=int(os.getenv("CAM",4))) as e:
    for arg in sys.argv[2:]:
        run(e,arg,sys.argv[1])
