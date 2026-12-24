"""Equivalent flexible wrist bundle, in SI. No feedback into the kinematic robot."""
import numpy as np
from scipy.spatial.transform import Rotation
from .model import I
N=18
LENGTH=.45
STEP=LENGTH/N
RADIUS=.005
MASS=.026
BEND=0.15   # N m/rad per joint, provisional
DAMP=0.002 # N m s/rad
ENDS=(('forearm_link',np.array([.043,-.050,.450])),('tool0',np.array([.045,-.078,-.003])))


def unit(v):
    return v / np.linalg.norm(v)

# Effective fit to the lower lead, 18 Dec HOME and seven 19 Dec poses.
# Tangents in clamp frames, ordered strap -> camera. The two physical wires are represented as one.
FEED=unit(np.array([0.25, -0.6, 0.9]))
RETURN=unit(np.array([-0.65, 0.6, 0.65]))
# A pre-curved lead has a material bend plane referenced to the strap.
NORMAL=Rotation.from_rotvec(FEED*0.23).apply(unit(np.cross(FEED,[0,1,0])))
REST_RADIUS=0.14

def basis(t,n):
    return np.column_stack((t,np.cross(n,t),n))

def transport(t,normal):
    # Minimal twist between consecutive capsule axes.
    frames=[basis(t[0],normal)]
    for prev,nxt in zip(t,t[1:]):
        cross=np.cross(prev,nxt)
        angle=np.arctan2(np.linalg.norm(cross),prev@nxt)
        if np.any(cross):
            normal=Rotation.from_rotvec(angle*unit(cross)).apply(normal)
        frames.append(basis(nxt,normal))
    return np.stack(frames)

def ends(frames):
    return np.array([frames[k][:3,:3]@p+frames[k][:3,3] for k,p in ENDS])

def initial(frames):
    """Circular polygon satisfying both pins and the prescribed length."""
    start,end=ends(frames)
    # Initialise the free arc between the two exit tangents.
    # Otherwise the initial polygon can run through the camera plate and
    # PhysX can trap the tip on the wrong side of that plate during reset.
    forearm=frames['forearm_link'][:3,:3]
    first=forearm@FEED
    # Seed the plate exit towards the free side, clear of the wrist.
    # The compliant tie then settles under its own restoring torque.
    last=frames['tool0'][:3,:3]@unit(np.array([-.65,-.4,.65]))
    na,nb=1,2
    chord=end-start-STEP*(first*na+last*nb)
    if np.linalg.norm(chord)>STEP*(N-na-nb):
        na=nb=0
        chord=end-start
    count=N-na-nb
    dist=np.linalg.norm(chord)
    if dist>LENGTH or dist<1e-8: raise ValueError('Cable span outside range')
    u=chord/dist
    # Start on the free side of the wrist. The tool turns independently
    # and its exit tangent alone can seed a loop through the wrist.
    bow=forearm@np.array([0.025, 0.18, 1])
    v=bow-u*(u@bow)
    if np.linalg.norm(v)<1e-5:v=np.cross(u,np.eye(3)[np.argmin(abs(u))])
    v/=np.linalg.norm(v)
    lo,hi=0.,2*np.pi
    for _ in range(52):
        a=(lo+hi)*.5
        if STEP*np.sin(a/2)/np.sin(a/(2*count))>dist: lo=a
        else: hi=a
    theta=(.5-(np.arange(count)+.5)/count)*a
    t=np.cos(theta[:,None])*u+np.sin(theta[:,None])*v
    t=np.vstack([np.tile(first,(na,1)),t,np.tile(last,(nb,1))])
    normal=forearm@NORMAL
    if not na:
        normal=transport([first,t[0]],normal)[-1,:,2]
    m=np.tile(I,(N,1,1))
    m[:,:3,3]=start+STEP*(np.cumsum(t,0)-t/2)
    m[:,:3,:3]=transport(t,normal)
    return m

def knots(poses):
    c=poses[:,:3,3]; h=poses[:,:3,0]*(STEP/2)
    return np.vstack([c[0]-h[0],(c[:-1]+h[:-1]+c[1:]-h[1:])/2,c[-1]+h[-1]])

def build(stage,frames,material):
    from pxr import UsdGeom, UsdPhysics as P, PhysxSchema as X, Gf, UsdShade, Sdf
    from .physx import write_pose
    poses=initial(frames)
    names=[f'/World/Lead/lead_{i:02}' for i in range(N)]
    nodes=[]
    for i,T in enumerate(poses):
        cap=UsdGeom.Capsule.Define(stage,names[i])
        cap.CreateAxisAttr('X')
        cap.CreateRadiusAttr(RADIUS)
        cap.CreateHeightAttr(STEP)
        p=cap.GetPrim()
        write_pose(p,T)
        P.RigidBodyAPI.Apply(p)
        P.MassAPI.Apply(p).CreateMassAttr(MASS/N)
        P.CollisionAPI.Apply(p)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(material,materialPurpose='physics')
        shape=X.PhysxCollisionAPI.Apply(p)
        shape.CreateContactOffsetAttr(.0005)
        shape.CreateRestOffsetAttr(0.)
        x=X.PhysxRigidBodyAPI.Apply(p)
        x.CreateSolverPositionIterationCountAttr(64)
        x.CreateSolverVelocityIterationCountAttr(12)
        x.CreateAngularDampingAttr(2.)
        x.CreateLinearDampingAttr(6.)
        x.CreateSleepThresholdAttr(0.)
        # Kinematic links deflect the lead without receiving feedback. Contacts with
        # props and stand remain two-way PhysX contacts. No control proxy.
        P.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel().SetTargets(
            [Sdf.Path(n) for n in names[:i]])
        nodes.append(cap)
    def pin(j,a,b,x,y):
        j.CreateBody0Rel().SetTargets([Sdf.Path(a)])
        j.CreateBody1Rel().SetTargets([Sdf.Path(b)])
        j.CreateLocalPos0Attr(Gf.Vec3f(*map(float,x)))
        j.CreateLocalPos1Attr(Gf.Vec3f(*map(float,y)))
        j.CreateCollisionEnabledAttr(False)
    for i,(frame,local) in enumerate(ENDS):
        j=P.Joint.Define(stage,f'/World/Lead/Pin{i}')
        pin(j,'/World/Robot/'+frame,names[0 if i==0 else -1],local,[(i-.5)*STEP,0,0])
        if i: j.CreateCollisionEnabledAttr(True)
        if i:
            r=Rotation.align_vectors(RETURN[None],np.array([[1.,0.,0.]]))[0]
            clamp=j
        else:
            r=Rotation.from_matrix(basis(FEED,NORMAL))
            strap=j
        x,y,z,w=r.as_quat().tolist()
        j.CreateLocalRot0Attr(Gf.Quatf(w,x,y,z))
    # A cable tie allows the end at the camera plate to pivot more
    # easily than the strap on the forearm.
    for i in range(0,N+1):
        if i==0:
            j=strap
        elif i==N:
            j=clamp
        else:
            j=P.Joint.Define(stage,f'/World/Lead/Bend{i:02}')
            pin(j,names[i-1],names[i],[STEP/2,0,0],[-STEP/2,0,0])
        for axis in ('transX','transY','transZ'):
            limit=P.LimitAPI.Apply(j.GetPrim(),axis)
            limit.CreateLowAttr(1.)
            limit.CreateHighAttr(-1.)
        # Torsional compliance carries the rest bend out from the strap.
        # The plate end can swivel freely about the cable itself.
        factor=2 if i==0 else 0.22 if i==N else 1
        for axis in (('rotY','rotZ') if i==N else ('rotX','rotY','rotZ')):
            drive=P.DriveAPI.Apply(j.GetPrim(),axis)
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(BEND*factor*np.pi/180)
            drive.CreateDampingAttr(DAMP*(3 if i in (0,N) else 1)*np.pi/180)
            rest=STEP/REST_RADIUS if 0<i<N and axis=='rotZ' else 0.
            drive.CreateTargetPositionAttr(np.degrees(rest))
            drive.CreateTargetVelocityAttr(0.)
    return nodes

def ribbon(pts):
    from .harness import spline,tube
    return tube(spline(pts,3*N+1),RADIUS,12)

def visual(stage,pts):
    from pxr import UsdShade,Sdf,Gf,UsdGeom
    from .usd_assets import new_mesh
    path='/World/FlexibleLead'
    p=new_mesh(stage,path,ribbon(pts))
    m=UsdShade.Material.Define(stage,path+'/Rubber')
    sh=UsdShade.Shader.Define(stage,path+'/Rubber/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.39)
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.009,.010,.012))
    sh.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(p).Bind(m)
    # The forearm attachment is a point on the tube. A cylinder here
    # would surround the elbow housing and obscure the cable exit.
    owner,point=ENDS[1]
    tie=UsdGeom.Cube.Define(stage,'/World/UR10e/'+owner+'/CableTie')
    tie.CreateSizeAttr(1.)
    tie.AddTranslateOp().Set(Gf.Vec3f(*point.tolist()))
    tie.AddScaleOp().Set(Gf.Vec3f(.009,.015,.022))
    UsdShade.MaterialBindingAPI.Apply(tie.GetPrim()).Bind(m)
    return UsdGeom.Mesh(p)

def refresh(mesh,pts):
    from pxr import Vt,Sdf
    a=ribbon(pts)
    with Sdf.ChangeBlock():
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a[:,:3],'f')))
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a[:,3:6],'f')))
