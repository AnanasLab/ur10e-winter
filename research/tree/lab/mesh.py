from data import *
from motion import *
from sorbonne_control.control import *
from scipy.spatial import ConvexHull

def hulls(g):
    s=g.s;m=s.model
    f=poses(target(Q0,WIDTH));it=np.linalg.inv(f['tcp']);
    for i in s.arm:
        k=s.names[i];a=m.geom_aabb[i];t=mat(m.geom_pos[i],np.roll(m.geom_quat[i],-1));j=m.geom_dataid[i]
        if 'shoulder' in k or k in ('base_link','upper_arm_link'):continue
        if not (k.startswith('wrist_') or k=='forearm_link'):
            t=it@f[k]@t;k='tcp'
        if j>-1:
            v=m.mesh_vert[m.mesh_vertadr[j]:m.mesh_vertadr[j]+m.mesh_vertnum[j]]
        else:
            v=a[:3]+np.stack(np.meshgrid(*[[-1,1]]*3),-1).reshape(-1,3)*a[3:]
        v=v@t[:3,:3].T+t[:3,3]
        if len(v)>12:v=v[ConvexHull(v).vertices]
        yield k,g.names[i],v

def surface(q, tree, hull, verbose=0):
    path=np.linspace(q[:-1],q[1:],13).reshape(-1,6)
    t=fk(path,0)
    pts=[]
    for k,n,v in hull:
        a=INV@t[k];r=(v@a[:,:3,:3].transpose(0,2,1)+a[:,None,:3,3])-np.r_[tree,0.]
        h=r[:,:,2];rad=np.hypot(*r[:,:,:2].transpose(2,0,1));
        dist=np.interp(h,[.0,.084,.114,.137,.166,.212,.314,.455,.54,.63,.66],[.076,.076,.155,.237,.237,.216,.19,.143,.065,.022,0]);
        err=rad-dist;idx=np.unravel_index(err.argmin(),err.shape);
        pts.append((round(err[idx]*1000),n,(r[idx]*1e3).round().astype(int).tolist(),round(rad[idx]*1e3),idx[0].item()%(len(q)-1)))
    if verbose:print(' min',sorted(pts)[:verbose]);
    return sorted(pts)[0]

if __name__=='__main__':
 g=Routes();hull=list(hulls(g.guard));print([(k,n,len(v))for k,n,v in hull]);
 for d in ([1.,0.],[-1.,0.],[-.9,.4],[-.85,-.5],[-.62,-.78],[.72,-.68]):
    c=np.array([.0,-.076]); d=np.array(d);d/=np.linalg.norm(d);print(d)
    for pitch in [.38,.5,.61,.72]:
        a=c-.32*d;b=c-.223*d;pts,r=stroke(a,b,pitch,.32);q,ok=ik(pts,r);print(pitch,end=' ');
        if not ok.all():print('ik',np.where(~ok)[0]);continue
        path=np.vstack((g.look[int(-np.sign(d[0]))],q,g.look[int(-np.sign(d[0]))]));print(g.fail(path),round(clear(path,c)*1000),end=' ');surface(path,c,hull,2)
 g.close()
