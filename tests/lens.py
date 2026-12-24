"""Audit out-of-field requests and the four pinhole products used in Isaac."""
import numpy as np
from sorbonne.lens import pinhole,RIG
for k,rig in RIG.items():
    source,xy=pinhole(k)
    w,h=rig['size']
    sw,sh=source['size']
    offset=np.array([(sw-w)/2,(sh-h)/2])
    if xy is None:
        assert not any(rig['D']) and source is rig
        print(k,'identity',w,h)
        continue
    K=np.asarray(rig['K'])
    P=np.asarray(source['K'])
    assert xy.shape==(h,w,2) and (xy>=0).all() and (xy <= [sw-1,sh-1]).all()
    np.testing.assert_allclose(P[:2,2]-K[:2,2],offset)
    np.testing.assert_array_equal(P[:2,:2],K[:2,:2])
    x,y=(xy-offset).transpose(2,0,1)
    print(k,w,h,'->',sw,sh,'recovered pixels',np.count_nonzero((x<0)|(x>w-1)|(y<0)|(y>h-1)))
    assert np.all(np.diff(x,axis=1)>0) and np.all(np.diff(y,axis=0)>0)
    # Forward project full pinhole rays back through the published distortion.
    x=(x-K[0,2])/K[0,0]
    y=(y-K[1,2])/K[1,1]
    k1,k2,p1,p2,k3=rig['D']
    r=x*x+y*y
    f=1+r*(k1+r*(k2+r*k3))
    u=K[0,0]*(x*f+2*p1*x*y+p2*(r+2*x*x))+K[0,2]
    v=K[1,1]*(y*f+2*p2*x*y+p1*(r+2*y*y))+K[1,2]
    err=np.hypot(u-np.arange(w),v-np.arange(h)[:,None])
    print('max reprojection error px',err.max())
    assert err.max()<.5
