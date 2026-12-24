"""Offline cross-check: a single, isolated, standing base. No corrections or motion."""
import numpy as np, cv2 as cv
from pathlib import Path

def check_registration(cams,parts,folder):
    import vision
    bases=[a for a in parts if a.f=='base' and a.up and a.n>=3 and a.err<1.6]
    if len(bases)!=1:
        print('Registration diagnostic requires one distinct upright base; not measured');return
    base=bases[0]; a=base.c.copy();a[2]=vision.HEIGHT['base']
    crops=[];centres=[]
    for cam in cams:
        fits=[]
        x,y=np.rint(cam.uv(a)).astype(int)
        for dv in (0,12,-12,24,-24,36,-36):
            for du in (0,16,-16,32,-32):
                uv=np.array([x+du,y+dv],float); h,w=cam.im.shape[:2]
                if min(*uv,w-uv[0],h-uv[1])<10:continue
                ray=cam.r@np.r_[cv.undistortPoints(uv.reshape(1,1,2),cam.K,cam.D).ravel(),1.]
                if ray[2]>-.1:continue
                pos=cam.c+ray*((a[2]-cam.c[2])/ray[2])
                if np.linalg.norm(pos-a)>138:continue
                q=vision.fit([cam],pos,['base'],True)
                if q is None or q.err>1.0 or np.linalg.norm(q.c-pos)>33:continue
                qq=vision.fit([cam],q.c,['base'],True)
                if qq and qq.err<1.0 and np.linalg.norm(qq.c-q.c)<4:fits.append(qq)
        tile=cv.warpAffine(cam.im[:,:,::-1],np.array([[3.,0,208-3*x],[0,3.,144-3*y]]),(416,288))
        ref=(255,210,0);found=(30,160,255)
        cv.drawMarker(tile,(208,144),ref,cv.MARKER_CROSS,36,3)
        if fits:
            q=min(fits,key=lambda q:q.err);centres.append(q.xy)
            delta=cam.uv(q.c)-cam.uv(a);d=float(np.linalg.norm(q.xy-a[:2]))
            print('BASE',cam.key,'xy mm',q.xy.round(1),'offset mm',round(d,1),'offset pixels',delta.round(1))
            u,v=np.rint(3*(cam.uv(q.c)-[x,y])+[208,144]).astype(int)
            cv.circle(tile,(int(u),int(v)),12,found,3,cv.LINE_AA);label=f'{cam.key}   {d:.1f} mm'
        else:label=cam.key+'   no match';print('BASE',cam.key,'not matched')
        cv.rectangle(tile,(0,0),(416,34),(40,32,20),-1);cv.putText(tile,label,(10,24),0,.68,(250,250,250),1,cv.LINE_AA);crops.append(tile)
    cv.imwrite(str(Path(folder)/'registration.jpg'),np.vstack((np.hstack(crops[:2]),np.hstack(crops[2:]))))
    if len(centres)==4:
        spread=max(np.linalg.norm(l-r) for l in centres for r in centres);print('BASE max separation mm',round(float(spread),1),'(single-view fits, not a calibration)')
        if spread>10: print('WARNING: major camera disagreement. Do not start motion; inspect calibration.')
