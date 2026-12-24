"""Sensitivity checks on recorded Isaac RGB; never imported in the project."""
from data import *
from vision import cameras,crown,find_star,Z
from spheres import spheres,evidence
from magnets import sockets, in_hand
from motion import offset
from hang import cap


def transform(o,gain,gamma):
    lut=(np.array(gain)[None,:]*255*(np.arange(256)[:,None]/255.)**gamma).clip(0,255).round().astype('uint8').reshape((256,1,3))
    return cameras(dict(o,images={k:cv2.LUT(v,lut) for k,v in o['images'].items()}))

def check(gain,gamma):
    stars=[];hand=[];sph=[];cups=[];total=bad=lost=0
    for i in range(17,29):
        o,R,S=read(i);views=transform(o,gain,gamma);c=crown(views);p,a=find_star(views);true=R['star'];yaw=np.arctan2(true[1,0],true[0,0]);delta=(a-yaw+np.pi/2)%np.pi-np.pi/2
        stars.append([np.linalg.norm(c-(R['leader'][:3,3]+Z*.596))*1000,np.linalg.norm(p-(true[:3,3]+Z*.108))*1000,abs(np.rad2deg(delta))]);
        balls=[k for k in R if k.startswith('ball')];centers=np.array([R[k][:3,3] for k in balls]);total+=len(balls)
        for p,s in spheres([evidence(c) for c in views]):
            ds=np.linalg.norm(centers[:,:2]-p[:2],axis=1);j=ds.argmin()
            if ds[j]>.016:bad+=1
            else:sph.append([ds[j]*1e3,abs(S[balls[j]]-p[2])*1e3])
        hangers=np.array([u[:3,3] for k,u in R.items() if k.startswith('noel')]);
        for p,s in sockets(views,c):cups.append(np.min(np.linalg.norm(hangers-p,axis=1))*1e3)
    for path in sorted(Path('data').glob('*-seen.pkl')):
        if path.name.split('-')[0] not in ('fir','berries','cones','sprig'):continue
        o,R,(k,w,b,cup,tcp)=read(path.stem);g=offset(w)+Z*.017
        eye=in_hand(transform(o,gain,gamma),tcp,g,cap(w,b,g))
        if eye is None:lost+=1;continue
        gt=R[k][:3,3]+R[k][:3,2]*(w/2+.00788);d=tcp[:3,:3].T@(gt-tcp[:3,3]);hand.append(np.linalg.norm(d-eye)*1000)
    def stats(x):return np.percentile(x,[50,90,100],axis=0).round(2).tolist() if len(x) else []
    print('gain',gain,'gamma',gamma,'star top_mm pos_mm yaw_deg',stats(stars),'balls',len(sph),total,'bad center count',bad,'bad radius count',sum(1 for d,r in sph if r>1.7),'cups',len(cups),stats(cups),'hand',len(hand),lost,stats(hand),flush=True)
if __name__=='__main__':
    for gain,gamma in [([1]*3,1),([.76]*3,1),([1.13,1.04,.91],.90),([.86,.97,1.12],1.16)]:check(gain,gamma)
