from vis import *
from plan import *
i=sys.argv[1];m=load.__globals__;m['S']=S+'/runs/'+i.rsplit('/',1)[0];m['Path']=lambda root: __import__('pathlib').Path(root)
exec(open(S+'/lab/vis.py').read().split("if __name__")[0].replace("/'survey'/","/"),globals())
S=os.environ['S']+'/runs/'+i.rsplit('/',1)[0]
cams,lab=load(i.split('/')[-1]);pl=Planner();parts=[p for p in detect(cams) if p is not None];print('scene',i)
for p in parts:
    f,c,r=min(lab,key=lambda x:np.linalg.norm(x[1][:2]-p.xy))
    if f!=p.f:continue
    print(p,'d',np.round(p.c-c,2),'real angles',Rotation.from_matrix(r).as_euler('ZYZ',degrees=True).round(2))
    if p.up and p.f!='base':
        base=min([x for x in parts if x.f=='base'],key=lambda x:np.linalg.norm(x.xy-[268,60]));parts2=[x for x in parts if np.linalg.norm(x.xy-base.xy)>77]
        if p not in parts2:continue
        mv=pl.plan(p,parts2,[],base)
        if mv:
            pos,rot=poses(mv.q);print(mv,'jaw-angle',np.arctan2(rot[3,1,0],rot[3,0,0])/DEG,'verts',pos.round(1)[[2,3,7,8]])
