from window_test import *
for filename in sorted([str(i) for i in range(17,29)]+[p.stem for p in Path("data").glob("*-starcheck.pkl")]):
    o,R,_=read(filename); v=cameras(o)
    if max(abs(o["q"]-rest))>.004:continue
    top=crown(v)
    t0=R["leader"][:3,3]+Z*.596
    if top is None or '-starcheck' in filename:top=t0
    sites3=np.array(list(sites(top)))
    actual={int(np.linalg.norm(sites3-t[:3,3],axis=1).argmin()):t[:3,3] for k,t in R.items() if k.startswith("noel")}
    for i,good,score,err,ss in measure(v,top,actual):
        if not good and score>.15 or good and score<.86:
            print(filename,i,good,round(float(score),2),round(float(err),2),ss)
