"""Build support functions in mm from Guide STL (centred at grasp) and the CAD contact envelopes."""
from vis import *
from scipy.spatial import ConvexHull
from sorbonne.winter import snow_geo
from sorbonne.model import shape_pose
import trimesh

def hull(points):return points[ConvexHull(points).vertices]

def support(f,v,n):
 geom=snow_geo(f);res=[]
 for g in geom:
    t=shape_pose(g);d=n@t[:3,:3];off=n@t[:3,3]*1000
    if g.get('type')=='sphere':w=g['size']*1000
    elif g.get('type')=='box':w=np.abs(d)@np.asarray(g['size'])*500
    else:w=np.max(1000*d@hull(np.array(g['vertices'])).T,axis=1)
    res.append(w+off)
 return np.max(res,axis=0)-n[:,2]*HEIGHT[f]

if __name__=='__main__':
 m=32
 n=np.stack(np.meshgrid(*([np.arange(-m,m+1)]*3),indexing='ij'),axis=-1).reshape(-1,3)
 r=np.linalg.norm(n,axis=1);ok=(r>m-2)&(r<m+2)
 norm=n[ok]/r[ok,None];lib={}
 for f in KEYS:
    mesh=trimesh.load(next((Path(S)/'cad/STL').glob('*_'+f+'.stl')))
    v=hull(np.array(mesh.vertices))-Z*HEIGHT[f]
    h=np.concatenate([(a@v.T).max(1) for a in np.array_split(norm,65)])
    z=support(f,v,norm)
    for key,data in [(f,h),('rest_'+f,z)]:
        a=np.zeros(len(n),np.int16);a[ok]=(data*100).round().astype(np.int16);lib[key]=a
    lib['v_'+f]=v.astype('f')
    print(f,len(v),len(h),h.min(),h.max(),z.min(),z.max())
 np.savez_compressed(S+'/project/guide.npz',**lib)
