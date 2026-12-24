"""Compare Classic part interfaces with Guide, independently of slicer build plate coordinates."""
import zipfile,os,pathlib,re
import numpy as np
import trimesh
from scipy.spatial import cKDTree
root=pathlib.Path(os.environ['S'])/'cad'
for a in sorted(root.glob('Classic/[A-Z]*.3mf')):
 z=zipfile.ZipFile(a);print(a.name)
 for i,f in zip((1,3,5,6),['base','scarf',*a.stem.lower().split('_')]):
    g=np.array(trimesh.load(next((root/'STL').glob('*_'+f+'.stl'))).vertices)
    v=np.array(re.findall(rb'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"',z.read(f'3D/Objects/object_{i}.model')),float)
    v[:,2]-=v[:,2].min()
    # align model offset using a cross-section at the interface, not the snowflake or nose
    is_body=f in ('base','scarf'); z0=(44 if f=='base' else 42)+9.8 if is_body else 0
    b=v[v[:,2]>z0-.2] if is_body else v[v[:,2]<.2]
    v[:,:2]-=.5*(b[:,:2].max(0)+b[:,:2].min(0))
    def d(x,y):
        a=np.linalg.norm(x[:,:2],axis=1);pts=x[(a<9)&((x[:,2]<12)|(x[:,2]>41) if is_body else (x[:,2]<12))]
        return len(pts),np.round([cKDTree(y).query(k)[0].max() for k in (x,pts)],5)
    print(f,len(g),len(v),'span guide/classic',np.ptp(g,0).round(2),np.ptp(v,0).round(2),'vertices; max errors full, mating',d(g,v),d(v,g))
