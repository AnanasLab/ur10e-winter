from capture import *
from sorbonne.model import objects
with Env(engine="isaac",quality="off") as e:
 for seed in sys.argv[1:]:
    start=time.monotonic(); task=make("ornaments",int(seed));be=e.scene.backend
    state=be.reset(objects(e.scene.cfg,dict(objects=task.props())),e.controller.frames)
    arr=[]
    names=[k for k in state["objects"] if k.startswith("ball")]
    for i in range(551):
        data=[]
        for k in names:
            obj=state["objects"][k];p=inv@obj["pose"]
            data.append([*p[:3,3]*1000,np.linalg.norm(obj["velocity"][:3])*1000,np.linalg.norm(obj["velocity"][3:]),np.degrees(np.arctan2(p[1,2],p[0,2])),p[2,2]])
        arr.append(data)
        state=be.advance(50,None)
    arr=np.array(arr); np.save(A/f"data/drift{seed}.npy",arr)
    print(seed,"wall",round(time.monotonic()-start,1))
    for k,a in zip(names,arr.transpose(1,0,2)):
        print(k,"d",round(2*a[0,2]),"exc",[round(np.linalg.norm(np.ptp(x[:,:2],0)),1) for x in np.array_split(a[:550],11)],"v",a[::50,3].round(1),"yaw",a[::50,5].round(0),flush=True)
