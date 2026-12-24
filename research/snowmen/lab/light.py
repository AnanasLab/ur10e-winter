"""Photometric stress of the perception on recorded Isaac RGB, same calibration and labels."""
from vis import *
import collections

def lights(cams,mode):
 for j,v in enumerate(cams):
    rgb=v.im
    if mode=='dim':rgb=cv.LUT(rgb,np.clip(np.arange(256)*.65+3,0,255).astype('uint8'))
    if mode=='warm':
        gain=np.array([1.13,1.03,.82])*(1.15 if j%2 else .95)
        rgb=cv.LUT(rgb,np.clip((np.arange(256)[:,None]/255)**1.17*255*gain,0,255).astype('uint8').reshape(-1,1,3))
    if mode=='soft':
        rgb=cv.GaussianBlur(cv.LUT(rgb,np.clip(np.arange(256)*.78+35,0,255).astype('uint8')),(5,5),.85)
    v.im=rgb;v.g=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
 return cams

def assess(n=16):
 for mode in ('normal','dim','warm','soft'):
    cnt=collections.Counter();xy=[];errs=[];t=time.monotonic()
    for i in range(n):
        cams,lab=load(i); ps=[p for p in detect(lights(cams,mode)) if p and p.n>=2 and p.err<2.6]
        cnt['total']+=len(lab);cnt['found']+=len(ps)
        for f,c,r in lab:
            if not ps:continue
            p=min(ps,key=lambda p:np.linalg.norm(p.xy-c[:2]));d=np.linalg.norm(p.xy-c[:2]);e=np.arccos(np.clip(p.r[:,2]@r[:,2],-1,1))/DEG
            if d<30 and f==p.f:
                cnt['form']+=1
                if e<20 and d<4:cnt['pose']+=1
                if r[2,2]>.999 and p.up:xy.append(d)
        for p in ps:
            if p.up:
                x=min(np.linalg.norm(p.xy-c[:2]) for f,c,r in lab);cnt['claimedUp']+=1
                if x>4:errs.append([i,p.f,round(x,1)])
    print(mode,dict(cnt),'upright',len(xy),np.round(np.percentile(xy,[50,90,100]),2) if xy else '-','bad',errs[:4],'t',round(time.monotonic()-t,1))

if __name__=='__main__':assess(int(sys.argv[1]))
