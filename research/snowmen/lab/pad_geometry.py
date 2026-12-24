"""Static check: mesh between finite pads on 14 already simulated grasps, no new robot commands.
Rerun with ./py "$PWD/lab/check_work.py" runs/submission/200/project pad_geometry
"""
from pathlib import Path
import csv,os,re,zipfile,functools
import numpy as np
import trimesh
import arm,plan,vision,agent
from vis import load
from sorbonne import model
S=Path(os.environ['S'])
@functools.lru_cache(None)
def mesh(f,src):
    if src=='Guide':
        m=trimesh.load(next((S/'cad/STL').glob('*_'+f+'.stl')))
        return np.asarray(m.vertices),np.asarray(m.faces)
    fn,index={'base':('Earmuffs_Hat',1),'scarf':('Earmuffs_Hat',3),'earmuffs':('Earmuffs_Hat',5),'hat':('Earmuffs_Hat',6),'pompom':('Pompom_Earmuffs',5)}[f]
    with zipfile.ZipFile(S/'cad/Classic'/f'{fn}.3mf') as ar:
        raw=ar.read(f'3D/Objects/object_{index}.model')
    v=np.array(re.findall(rb'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"',raw),float)
    faces=np.array(re.findall(rb'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"',raw),int)
    assert len(faces)==raw.count(b'<triangle ') and len(v)==raw.count(b'<vertex ')
    v[:,2]-=v[:,2].min()
    b=v[v[:,2]>{'base':53.6,'scarf':51.6}[f]] if f in ('base','scarf') else v[v[:,2]<.2]
    v[:,:2]-=.5*(b[:,:2].max(0)+b[:,:2].min(0))
    return v,faces

def span(vertices,faces):
    """Clip triangles to y,z footprint of pads, preserving cut-edge vertices."""
    dims=np.array([13.5,32.5]); yz=vertices[:,1:]
    inside=np.all(np.abs(yz)<=dims,axis=1);x=vertices[inside,0]
    lo=x.min();hi=x.max()
    cross=faces[~inside[faces].all(axis=1)]
    a=vertices[cross]; a=a[np.any((a[:,:,0]<lo)|(a[:,:,0]>hi),axis=1)]
    a=a[((a[:,:,1:].min(axis=1)<=dims)&(a[:,:,1:].max(axis=1)>=-dims)).all(axis=1)]
    for tri in a:
        poly=list(tri)
        for k,r,s in [(1,13.5,1),(1,13.5,-1),(2,32.5,1),(2,32.5,-1)]:
            if not poly: break
            nextpoly=[];v=poly[-1];dist=s*v[k]-r
            for u in poly:
                d=s*u[k]-r
                if (dist<=0)!=(d<=0):nextpoly.append(v+(u-v)*(dist/(dist-d)))
                if d<=0:nextpoly.append(u)
                v=u;dist=d
            poly=nextpoly
        for pt in poly:lo=min(lo,pt[0]);hi=max(hi,pt[0])
    return hi-lo,(hi+lo)/2

def check(name,m,gap,xyz,R):
    q=m.q[3];w=m.w;f=m.p.f
    def pads(pre):return model.last(model.fk(q,pre))
    # place both fingers at their nominal opening, computed from simplified collider support
    i,j=0.,255.
    for _ in range(32):
        k=.5*(i+j)
        if model.gap(pads(k))*1000>w:i=k
        else:j=k
    poses=pads((i+j)/2)
    assert abs(model.gap(poses)*1000-w)<1e-5
    T=np.linalg.inv(arm.TABLE)@poses['tcp'];rot=T[:3,:3]
    c=(np.linalg.inv(arm.TABLE)@(.5*(poses['left_inner_finger_pad'][:,3]+poses['right_inner_finger_pad'][:,3])))[:3]*1000
    record={'trial':name,'form':f,'plan':w,'isaac_gap':gap}
    for src in ('Guide','Classic'):
        v,faces=mesh(f,src);inpad=(v@R.T+xyz-c)@rot
        width,offset=span(inpad,faces)
        record.update({src+'_width':width,src+'_offset':offset})
    record.update(Classic_minus_plan=record['Classic_width']-w,Classic_minus_Guide=record['Classic_width']-record['Guide_width'],offset_change=record['Classic_offset']-record['Guide_offset'])
    return {k:round(v,5) if isinstance(v,(np.floating,float)) else v for k,v in record.items()}

sizes=[a['size'] for a in model.ARM['attachments'] if a['body'] in model.RUBBER_PADS];assert np.allclose(sizes,[[.027,.065,.0075]]*2)
log=(S/'runs/transfer_f.log').read_text();rows=[]
for key,points,idx in [('repeat/104/6',[[506.8,165.0]],9),('c/20/46',[[-64.3,86],[-58.1,-98.6],[188.1,89.5],[359.6,-95.5]],6)]:
    cams,lab=load(key)
    b=agent.Builder(None);b.towers=list(np.asarray(points));ps=b.scan(cams);dec=b.choose(ps)
    m=dec[0];assert m.p.f=='base' and not m.insert
    assert 'pair '+key+' '+str(m) in log
    f,c,r=lab[idx]; assert f=='base'
    gap=float(re.search('end '+key+r' gap (\S+)',log)[1])
    rows.append(check(key,m,gap,c-vision.HEIGHT[f]*r[:,2],r));b.planner.guard.close()
pl=plan.Planner()
for row in (S/'runs/insert_f.log').read_text().splitlines()[:12]:
    i,f,x,y,u,v,yaw,*etc=row.split();x,y,u,v,yaw=map(float,(x,y,u,v,yaw))
    base=vision.Part('base',np.array([u,v,24.]),np.eye(3),0,1,4)
    R=arm.rz(yaw*arm.DEG)
    p=vision.Part(f,np.array([x,y,vision.HEIGHT[f]]),R,0,1,4)
    m=pl.plan(p,[p,base],[],base);assert m and m.insert
    gap=float(re.search('insert '+i+' '+f+r' OK (\S+)',log)[1])
    rows.append(check('insert_'+i,m,gap,np.array([x,y,0.]),R))
pl.guard.close()
assert len(rows)==14
with (S/'evidence/pad_geometry.csv').open('w',newline='') as stream:
    csvout=csv.DictWriter(stream,fieldnames=rows[0]);csvout.writeheader();csvout.writerows(rows)
for r in rows:print(*r.values())
# Additional static comparison: rotate the grip around an upright base axis
# at the nominal depth of the base pickup. This is not a reachability estimate.
angles=[]
for phi in range(180):
    p=phi*arm.DEG; record={'angle_deg':phi}; R=arm.rz(p)
    center=np.array([0,0,vision.HEIGHT['base']-14+32.5])
    for src in ('Guide','Classic'):
        v,faces=mesh('base',src)
        width,offset=span((v-center)@R,faces)
        record.update({src+'_width':width,src+'_offset':offset})
    record.update(dw=record['Classic_width']-record['Guide_width'],dx=record['Classic_offset']-record['Guide_offset'])
    angles.append({k:round(v,5) for k,v in record.items()})
for x in ['dw','dx','Classic_offset','Classic_width']:
    vals=np.array([d[x] for d in angles]);print('angle grid',x,'min/max',min(vals),max(vals),'largest',angles[np.abs(vals).argmax()])
with (S/'evidence/base_rotation.csv').open('w',newline='') as stream:
    csvout=csv.DictWriter(stream,fieldnames=angles[0]);csvout.writeheader();csvout.writerows(angles)
