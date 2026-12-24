"""Visual confirmation on diagnostic RGBs. Pose only labels, not detections."""
import sys
sys.path.insert(0,'dev/spruce')
from data import *
from vision import occupied,cameras,Z
from motion import rest
from magnets import sites

def samples(sources):
 for name in sorted(Path('data').glob('*-0-starcheck.pkl')):
    prefix=name.stem.split('-0-starcheck')[0]
    if prefix.split('-')[0] not in sources:continue
    o,_,_=read(name.stem); start=cameras(o)
    files=sorted(Path('data').glob(prefix+'-*-check.pkl'),key=lambda f:int(f.stem.split('-')[2]))
    for f in files:
        o,R,(k,w,b,cup,tcp)=read(f.stem)
        if cup is None:continue
        vs=cameras(o); t=R[k];x=t[:3,3];r=w/2;pole=x+t[:3,2]*(r+.00788);d=min(np.linalg.norm(T[:3,3]-pole) for key,T in R.items() if key.startswith('noel'))
        near=max(abs(o['q']-rest))<.001
        pt=cup-Z*(r+.008); pts=np.array(list(sites(R['leader'][:3,3])))
        idx=int(np.argmin(np.linalg.norm(pts-cup,axis=1)))
        yield f.stem[:-6],k,idx,near,d,int(round(1000*(x-pt)[2])),pt,r,start if near else start[2:],vs if near else vs[2:]

def check(src):
 for name,k,idx,near,d,dz,p,r,start,after in samples(src):
    dif=np.array([occupied([s],[v],p,r) for s,v in zip(start,after)])
    low=p-.014*Z
    delta=np.array([occupied([s],[v],low,r) for s,v in zip(start,after)])
    up=p+.014*Z
    upper=np.array([occupied([s],[v],up,r) for s,v in zip(start,after)])
    print(name,k,idx,'ok' if d<.01 else 'no',round(d*1000),dz,'/'.join(map(str,np.round(dif,2))), 'max low mid high', int(max(delta)*100),int(max(dif)*100),int(max(upper)*100))
if __name__=='__main__':check(sys.argv[1:] or ['spruce','holly','arch','pine'])
