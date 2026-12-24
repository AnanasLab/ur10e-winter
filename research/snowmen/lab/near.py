"""Study how adjacent parts suppress a peak on the table plane. Debug crops only."""
from check_last import S, load, np, vision, agent
import sys
import cv2 as cv

def heat(cams):
 step=2
 y,x=np.mgrid[-275:275:step,-655:655:step]; pts=np.stack((x,y,np.full_like(x,26)),axis=2).astype('f')
 scores=[]
 for v in cams:
    q=v.grid(pts); signal=q[:,:,0]*.63+q[:,:,1]*.37
    m=np.median(signal[signal>25]) if (signal>25).any() else 120
    scores.append(np.clip((signal-m-20)/64,0,1))
 s=np.sort(scores,axis=0);a=s[-2]*.74+s[-3]*.26;b=cv.GaussianBlur(a,(0,0),3.6)
 return x,y,pts,a,b

def peaks(b):
 d=cv.distanceTransform((b>.35).astype('uint8'),cv.DIST_L2,5)
 return cv.GaussianBlur(d,(0,0),1.2)+b*4

def diagnostic(key):
 cams,lab=load(key);x,y,pts,a,b=heat(cams); ps=agent.Builder(None).scan(cams);fitted=vision.find(cams);pks=peaks(b)
 for i,(f,c,r) in enumerate(lab):
    if c[2]>53:continue
    d=min((np.linalg.norm(c[:2]-p.xy) if f==p.f else 1000 for p in ps),default=1000)
    if d<30:continue
    ds=np.hypot(x-c[0],y-c[1]);pm=ds<22
    n=min([np.linalg.norm(c[:2]-p.xy) for p in ps],default=1000)
    q=np.unravel_index((pks*pm).argmax(),b.shape); print(key,i,f,c.round(2),'peak',round(pks[q],1),'at',pts[q][:2],'near',round(n))
    print(' max candidates',[(p[:2].astype(int).tolist(),int(p[2])) for p in fitted if np.linalg.norm(p[:2]-c[:2])<110])
    print(' fit centre only',vision.fit(cams,np.r_[c[:2],26]))
    print(' isolated after suppression')
    for K in (35,42,49):
        e=b.copy()
        for p in ps:
            if np.linalg.norm(p.xy-c[:2])<40:continue
            e[np.hypot(x-p.xy[0],y-p.xy[1])<K]=0
        z=peaks(e);q=np.unravel_index((z*pm).argmax(),b.shape);o=pts[q];print('  ',K,round(z[q],1),o[:2],vision.fit(cams,o))
if __name__=='__main__':
 for key in sys.argv[1:]:diagnostic(key if '/' in key else int(key))
