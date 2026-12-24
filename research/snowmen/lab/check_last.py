"""Compare available actions at late decisions in the Isaac development set."""
import pathlib,os,sys,numpy as np,re,time
S=pathlib.Path(os.environ["S"]);sys.path.insert(0,str(S/os.environ.get("PR","work")))
import agent,arm,plan,vision
from vis import load

def state(key):
 cams,lab=load(key)
 b=agent.Builder(None);b.towers=[c[:2] for f,c,r in lab if f=="base" and r[2,2]>.99 and any(ff=="scarf" and cc[2]>57 and np.linalg.norm(cc[:2]-c[:2])<5 and rr[2,2]>.99 for ff,cc,rr in lab)]
 print(key,"protected (diagnostic)",np.round(b.towers,1))
 print("left (diagnostic)",[f+" "+str(np.round(c,1))+" tilt="+str(round(np.degrees(np.arccos(np.clip(r[2,2],-1,1))))) for f,c,r in lab if not any(np.linalg.norm(t-c[:2])<20 for t in b.towers)])
 cp=vision.find(cams);print("peaks",[list(map(int,p)) for p in cp if not any(np.linalg.norm(p[:2]-c)<78 for c in b.towers)])
 ps=b.scan(cams);print("seen",ps);print("choice",b.choose(ps));return b,ps,cams

if __name__=="__main__":
 for key in sys.argv[1:]:
    if key.endswith("/last"):
        f=S/"runs"/key[:-5];key=key[:-4]+str(max(int(i.name) for i in f.iterdir() if i.is_dir()))
    state(key)
