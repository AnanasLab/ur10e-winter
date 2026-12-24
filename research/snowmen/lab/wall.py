"""Diagnose why candidate stages fail selected late decisions. No arm decisions from labels."""
from check_last import *
def analyse(b,ps,cams):
 for p in ps:
    if p.f not in ("scarf","base") or len(ps)>6:continue
    print("\n",p,"closest",[ (s.f,round(np.linalg.norm(s.xy-p.xy))) for s in ps if s is not p],"sites",plan.staging(p,ps,b.towers)[:3].tolist())
    for r in [False,True]:
        st=time.monotonic();m=b.plan(p,ps,b.towers,relocate=r)
        print(r,"full",m,round(time.monotonic()-st,2))
        if m:continue
        m=b.plan(p,[p],b.towers,relocate=r);print("no clutter",m)
        print("no towers",b.plan(p,ps,[],relocate=r))
        if not m:print("free",b.plan(p,[p],[],relocate=r))
if __name__=="__main__":
 for key in sys.argv[1:]:analyse(*state(key))
