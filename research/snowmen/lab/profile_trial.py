"""Isolated Isaac development only. No device I/O; impose stricter limits before Motion.submit."""
import os,sys,pathlib,asyncio,json
S=pathlib.Path(os.environ["S"]); sys.path.insert(0,str(S/"versions"/"profile"))
import agent
from trial import Client,Env,Session,make,np
from check_slow import Check
class Measured(Client):
    def __init__(self,*a,strict=False):
        super().__init__(*a); self.strict=strict;self.check=Check() if strict else None
    def call(self,op,**kw):
        if self.strict and op=="send" and kw["channel"]=="arm":
            o=self.e.observe();pts=np.vstack([o["q"],kw["q"]]);gap=o["gripper_width"]*1000
            try:self.check.path(pts,gap,kw["t"])
            except ValueError as ex:
                print("profile reject",ex,flush=True)
                self.ids[kw["id"]]=dict(status="rejected",reason=str(ex),start=o["time"],end=o["time"])
                return True
            print("profile accept",len(kw["q"]),np.round(self.check.rates[-1],5),"duration",kw["t"][-1])
        return super().call(op,**kw)
if __name__=="__main__":
    with Env(engine="isaac",camera_hz=5) as e:
        for k in sys.argv[1:]:
            strict=k.startswith("s"); i=int(k[1:]);name="slow" if strict else "repeat"
            t=make("snowmen",i);print("SCENE",name,i,[s["form"] for s in t.specs]);client=Measured(e,t,S/"runs"/name/str(i),strict=strict)
            asyncio.run(agent.run(Session(client)))
            client.log();report=t.finish(e);print("RESULT",report)
            (client.folder/"result.json").write_text(json.dumps(report,indent=2))
            if strict:client.check.c.close()
