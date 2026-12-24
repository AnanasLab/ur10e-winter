from vis import *
from scipy.spatial import ConvexHull
cams,lab=load(int(sys.argv[1]));i=0
acc=[]
for j in map(int,sys.argv[2:]):
 f,c,r=lab[j];row=[]
 for v in cams:
    p=Patch(v,c); rgb=np.repeat(p.g[...,None],3,axis=-1)
    rgb=cv.resize(rgb,(322,322))
    z=CAD['v_'+f]@r.T
    x=(z@p.uv.T)/(1+(z@p.a[:,None])/p.dist)
    pts=(x*2/.8+160.5);co=cv.convexHull(pts.astype('f')).astype('i')
    cv.polylines(rgb,[co],True,(0,255,255),1,cv.LINE_AA)
    if p.extract():
        cs=cv.findContours(p.mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0];cv.drawContours(rgb,[z*2 for z in cs],-1,(0,50,245),1)
    row.append(rgb)
 acc.append(np.hstack(row))
cv.imwrite(S+'/lab/overlay.jpg',np.vstack(acc))
