import numpy as np, os, sys, time, pickle
from pathlib import Path
from sorbonne_control import Env
from scenarios import make
from sorbonne.model import table_pose
from rig import profile,extrinsics
A=Path(os.environ["A"])
inv=np.linalg.inv(table_pose())

def sample(e):
    obs=e.observe()
    stamp=e.latest[0]
    obs.update(frames={k:dict(K=profile()[k]["K"],T_base_camera=extrinsics(obs["q_image"],k),capture=stamp*.008) for k in obs["images"]},tick=e.tick)
    return obs

def reference(e):
    return {k: inv @ v["pose"] for k,v in e.scene.truth["objects"].items()}

if __name__=="__main__":
  t=time.monotonic()
  with Env(engine="isaac",quality="rtx-speed") as e:
    for arg in sys.argv[1:]:
        task=make("ornaments",int(arg)); e.reset(task.props());task.attach(e)
        obs=sample(e)
        print("scene",arg,round(time.monotonic()-t,2),{k:v.shape for k,v in obs["images"].items()},flush=True)
        with open(A/f"data/{arg}.pkl","wb") as f:
            pickle.dump((obs,reference(e),{p["name"]:p["size"][0]/2 for p in task.props()}),f,protocol=5)
