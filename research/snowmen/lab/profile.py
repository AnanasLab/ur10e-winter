from vis import *
def sample(p,x):
 return cv.remap(p.g,(x/p.step+p.m).astype('f'),None,cv.INTER_LINEAR).astype('f')
cams,lab=load(0)
for idx in (0,1,8):
 f,c,r=lab[idx];print(f)
 for v in cams:
    if f=='base' and v.key=='wrist':continue
    p=Patch(v,c); z=CAD['v_'+f]@r.T
    x=(z@p.uv.T)/(1+(z@p.a[:,None])/p.dist)
    H=(DIR@x.T).max(1);rho=(H[:,None]/np.maximum(.01,DIR@DIR.T)).min(0)
    rad=np.arange(-10,10)
    g=sample(p,DIR[:,None,:]*(rho[:,None,None]+rad[None,:,None]))
    print(v.key,round(p.scale,3));
    for i in range(0,len(DIR),5):print('%3d %4.1f '%(i*9,rho[i]),' '.join('%3d'%x for x in g[i]))
