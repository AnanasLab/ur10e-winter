"""Run from directory containing geometry.npz (Innerscene, CC0). Millimetres, +Z up, front -Y."""
from pathlib import Path
import numpy as np, trimesh as t, manifold3d as md
from math import sin,cos,pi,sqrt,radians
M=md.Manifold
out=Path("kit/STL"); out.mkdir(parents=True,exist_ok=True)
data=np.load("geometry.npz")
def source(name):
 return [t.Trimesh(data[name+str(i)+'v'],data[name+str(i)+'f'],process=False) for i in range(3 if name=='Snowballs' else 1)]
def solid(m):
 return M(md.Mesh64(np.ascontiguousarray(m.vertices,dtype='d'),np.ascontiguousarray(m.faces,dtype=np.uint64)))
def join(*a):return M.batch_boolean(a,md.OpType.Add)
def orb(x,y,z,a,b=None,c=None,rot=(0,0,0),n=40):
 return M.sphere(1,n).scale((a,b or a,c or a)).rotate(rot).translate((x,y,z))
def stroke(p,q,r):return M.batch_hull([orb(*p,r,n=20),orb(*q,r,n=20)])
def rev(ps,n=144):return M.revolve(md.CrossSection([np.array(ps,dtype=float)]),n)
def disk(prof,n=144):return rev([(0,prof[0][1]),*prof,(0,prof[-1][1])],n)
def below(m,z):return m.trim_by_plane((0,0,-1),-z)
def above(m,z):return m.trim_by_plane((0,0,1),z)
def snow(i,r,z):
 p=source('Snowballs')[i];v=p.vertices[:,[0,2,1]].copy();v[:,1]*=-1;v[:,2]-=[272,685,1000][i]
 p.vertices=v
 p=t.remesh.subdivide_loop(p.vertices,p.faces,iterations=2)
 p=t.Trimesh(*p,process=False);v=p.vertices.copy()
 rad=np.linalg.norm(v,axis=1); unit=v/np.maximum(rad,.01)[:,None]
 v=unit*(r*(1+0.52*(rad/np.median(rad)-1)))[:,None]
 v[:,2]+=z;p.vertices=v
 return solid(p).rotate((0,0,18))
# Two coaxial pins. Flat annuli take the load, cone tips guide insertion.
PIN_R=4.0
PIN_H=10.0
BORE_R=PIN_R+.65
def cup(m,z,r,h):
 cut=disk([(r+.55,z),(r+.55+h-1,z+h-1),(r+.55+h+.85,z+h),(r+.55+h+3,z+h+3)])
 pin=disk([(PIN_R+.4,z-.4),(PIN_R,z+.32),(PIN_R,z+PIN_H-3.2),(1.7,z+PIN_H-.2),(1.3,z+PIN_H)],96)
 return (m-cut)+pin
def socket(m,z):
 ceiling=z+PIN_H-2.2
 void=disk([(BORE_R+2.5,z-1),(BORE_R+1.5,z),(BORE_R,z+1.5),(BORE_R,ceiling),(.7,ceiling+BORE_R-.7)],96)
 return m-void
def toe(m,z,r,h):
 # Keep one complete latitude of the original snowball, then loft to the
 # seating cone with a cubic Hermite curve along every meridian.
 mesh=m.to_mesh64()
 v=mesh.vert_properties[:,:3]
 f=mesh.tri_verts.astype(int)
 keep=f[v[f,2].min(1)>=z+h+3.5]
 pairs=np.vstack([keep[:,[0,1]],keep[:,[1,2]],keep[:,[2,0]]])
 _,first,num=np.unique(np.sort(pairs,axis=1),axis=0,return_index=True,return_counts=True)
 edges=pairs[first[num==1]]
 ids=edges[:,0]
 assert len(np.unique(ids))==len(ids)
 ids=ids[np.argsort(np.arctan2(v[ids,1],v[ids,0]))]
 assert set(zip(ids,np.roll(ids,-1)))==set(map(tuple,edges))
 n=len(ids)
 top=v[ids]; R=np.linalg.norm(top[:,:2],axis=1); unit=top[:,:2]/R[:,None]
 a=h-1.5
 L=top[:,2]-z-a
 end_slope=(z+(25.5 if h==7 else 19.4)-top[:,2])/R
 def ring(radius,height):
  return np.column_stack((unit*np.broadcast_to(radius,(n,))[:,None],np.broadcast_to(z+height,(n,))))
 rings=[ring(r-.28,0),ring(r+.28,.28),ring(r+a,a)]
 for t0 in np.arange(1,14)/14:
  radius=r+a+L*t0+(R-r-a-L)*(3*t0*t0-2*t0**3)+L*(end_slope-1)*(t0**3-t0**2)
  rings.append(ring(radius,a+t0*L))
 faces=[keep]; prev=len(v)+np.arange(n)
 faces.append(np.column_stack((np.full(n,len(v)+n*len(rings)),np.roll(prev,-1),prev)))
 for j in range(len(rings)):
  nxt=prev+n if j<len(rings)-1 else ids
  faces.extend([np.column_stack((prev,np.roll(prev,-1),np.roll(nxt,-1))),np.column_stack((prev,np.roll(nxt,-1),nxt))])
  prev=nxt
 import trimesh
 s=trimesh.Trimesh(np.vstack([v,*rings,[0,0,z]]),np.vstack(faces),process=False)
 s.remove_unreferenced_vertices()
 assert s.is_volume
 return solid(s)
def flake(radius=12):
 def point(x,z):
  return (x,-sqrt(38**2-x*x-z*z)-.22,z+24)
 a=[orb(*point(0,0),2.3)]
 for i in range(6):
  ang=i*pi/3
  def pt(d,s=0):return point(d*sin(ang)+s*cos(ang),d*cos(ang)-s*sin(ang))
  a.extend([stroke(pt(0),pt(6),1.22),stroke(pt(6),pt(radius),1.22)])
  for j in [-1,1]:a.append(stroke(pt(6.5),pt(9.5,j*3.4),1.08))
 return join(*a)
def base():
 b=below(above(snow(0,38,24),.8),51)
 foot=disk([(29.3,0),(30.3,1),(31.2,2.5),(31.5,3.6),(31.5,5)])
 return cup(join(b,foot,flake()),44,15.5,7)
def mitten():
 a=orb(29,-4,70,7.6,8.8,10.5,(0,-13,0))
 b=orb(31.6,-10.3,71.3,3.9,4.1,5.35,(14,14,-10))
 c=orb(26.3,-3,62,8.2,8.6,4.4,(0,-14,0))
 return join(a,b,c)
def scarf():
 ring=source('Knitted scarf')[0]
 v=ring.vertices[:,[0,2,1]].copy();v[:,1]*=-1;v[:,2]-=888
 ring.vertices=v*[.153,.153,.126]+[0,0,86.4]
 collar=solid(ring).rotate((0,0,18))
 core=disk([(22,82),(23.4,84),(23.9,89.3),(23.6,90.7),(22.9,91.55),(21.9,92)])
 def tail(angle,low,w):
  ps=[]
  for z in np.linspace(low,87,9):
   d=sqrt(29**2-(z-69.5)**2)+.65+max(z-81,0)*.38
   ps.append(orb(0,-d,z,w,2.1,2.45,n=32).rotate((0,0,angle+(87-z)*.25)))
  return join(*[M.batch_hull([a,b]) for a,b in zip(ps,ps[1:])])
 return join(collar,core,tail(22,62,5.05),tail(41,68,4.6))
def body():
 b=toe(below(snow(1,29,69.5),85),44,15.5,7)
 hands=mitten()
 buttons=[]
 for z in [59.7,69.4,79.1]:
  y=-sqrt(29**2-(z-69.5)**2)
  buttons.append(orb(0,y,z,3.35,2.35,3.35))
 m=below(join(b,hands,hands.mirror((1,0,0)),scarf(),*buttons),92)
 return socket(cup(m,86,12,6),44)
def hat():
 objs=[]
 for name in ['Top hat','Hat band']:
  p=source(name)[0];v=p.vertices[:,[0,2,1]].copy();v[:,1]*=-1;v[:,2]-=1126
  k=.179 if name=="Hat band" else .165; p.vertices=v*[k,k,.137]
  objs.append(solid(p).rotate((0,0,18)).translate((0,0,118)))
 return objs[0]+objs[1].hull()
def wool():
 dome=orb(0,0,117,21.7,21.7,16.5,n=80)
 pomp=orb(-2,0,137.2,7.2,n=56)
 edge=rev([(16,112),(20,112),(21,112.6),(22.45,114.4),(22.45,118.6),(21.5,120),(16,120)])
 ribs=[orb(0,-21.9,116.3,1.52,1.2,3.45,n=24).rotate((0,0,a)) for a in range(0,360,9)]
 return join(edge,dome,pomp,*ribs).rotate((0,4,0)).translate((-8.1,0,2.3))
def ears():
 a=orb(21,0,106,5,8.7,10.3,rot=(0,5,0),n=56)
 b=orb(24.6,0,106,2.85,6.4,7.8,n=48)
 band=orb(0,0,105,24,3.8,24,n=88)-orb(0,0,105,20,5,20,n=88)
 e=a+b
 return join(e,e.mirror((1,0,0)),above(band,105))
def head(kind):
 zc=105.4
 b=toe(snow(2,22,zc),86,12,6)
 def pos(x,z,dy=0):return (x,-sqrt(22**2-(z-zc)**2-x*x)+dy,z)
 eyes=[]
 for i in [-1,1]:
  x=7.85*i; p=pos(x,110,-.1)
  eyes.append(orb(*p,2.65,1.85,3.08,(0,0,21*i),n=48))
 smile=[orb(*pos(x,98.2+.034*x*x,-.15),1.3,n=28) for x in np.linspace(-10.5,10.5,7)]
 carrot=disk([(3.35,0),(3.95,2.6),(3.75,4.6),(2.85,8.8),(1.12,14.2),(.68,14.64),(.23,14.8)],56).rotate((79,0,9)).translate((0,-19.1,105))
 return socket(join(b,*eyes,*smile,carrot,[hat,wool,ears][kind]()),86)
def save(obj,name,z):
 obj=obj.translate((0,0,-z)).simplify(.001)
 print(name,obj.status(),obj.num_tri(),[round(i.volume(),1) for i in obj.decompose()][:10],flush=True)
 mesh=obj.to_mesh();a=t.Trimesh(mesh.vert_properties[:,:3],mesh.tri_verts)
 for H in [0,44-z,51-z,86-z,92-z]:
  a.vertices[abs(a.vertices[:,2]-H)<.002,2]=H
 a.export(out/(name+'.stl'))
 p=t.load(out/(name+'.stl')); print(p.is_volume,p.body_count,p.bounds.round(3),flush=True)
if __name__=='__main__':
 save(base(),'01_base',0)
 save(body(),'02_scarf',44)
 for i,name in enumerate(['03_hat','03_pompom','03_earmuffs']):save(head(i),name,86)
