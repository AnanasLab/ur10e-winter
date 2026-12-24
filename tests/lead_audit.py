from sorbonne.model import *
from sorbonne_control.control import poses
from sorbonne.lead import *
from scipy.spatial import ConvexHull
import sys
a=np.load(sys.argv[1])
def hull_distance(q,h,tri):
    # Max signed plane distance is a lower bound outside a convex hull.
    # An orthogonal projection can fall outside the closest face. In that
    # case the closest point lies on an edge (possibly at a vertex).
    signed=np.einsum('ij,kj->ik',q,h[:,:3])+h[:,3]
    face=signed.argmax(1)
    d=signed.max(1)
    candidates=np.flatnonzero((d>0)&(d<RADIUS))
    proj=q[candidates]-d[candidates,None]*h[face[candidates],:3]
    outside=(np.einsum('ij,kj->ik',proj,h[:,:3])+h[:,3]).max(1)>0
    if outside.any():
        start=tri.reshape(-1,3)
        vec=(np.roll(tri,1,axis=1)-tri).reshape(-1,3)
        norm2=(vec*vec).sum(1)
        for i in candidates[outside]:
            delta=q[i]-start
            t=np.clip((delta*vec).sum(1)/norm2,0,1)
            d[i]=np.linalg.norm(delta-t[:,None]*vec,axis=1).min()
    return d

sh=[]
for name,g in robot_shapes():
    t=shape_pose(g)
    v=np.array(g['vertices']) if 'vertices' in g else np.array(list(itertools.product([-1,1],repeat=3)))*g['size']/2
    v=v@t[:3,:3].T+t[:3,3]
    hull=ConvexHull(v)
    sh.append((name,g['name'],hull.equations,v[hull.simplices]))
hits={}
for i,x in enumerate(a['q']):
    T=poses(x)
    w=a['lead'][i]
    p=(w[:-1,None]+np.arange(5)[None,:,None]*np.diff(w,axis=0)[:,None,:]/5).reshape(-1,3)
    for k,n,h,tri in sh:
        q=(p-T[k][:3,3])@T[k][:3,:3]
        # exclude clamp zones on the two attached links only
        if k=='tool0':q=q[:-1]
        if k=='forearm_link':q=q[2:]
        d=hull_distance(q,h,tri)-RADIUS
        if d.min()<-.00025:hits.setdefault(n,[]).append((i,d.min(),d.argmin()))
for k,l in hits.items():print(k,len(l),l[0][0],l[-1][0],min(l,key=lambda x:x[1]))
assert not hits, "lead intersects robot outside clamp zones"
if 'length' in a:
    print('Length range (m)',a['length'].min(),a['length'].max())
    assert np.max(abs(a['length']-LENGTH)) < .0005
    assert a['pin'].max() < .00025 and a['gap'].max()<.00025
print('peak step' ,np.max(np.linalg.norm(np.diff(a['lead'],axis=0),axis=-1)))
