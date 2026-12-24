from pathlib import Path
import os,sys,pickle,cv2,numpy as np
A=Path(os.environ["A"])
cv2.setNumThreads(1)
def read(i):
 with open(A/f"data/{i}.pkl","rb") as f:return pickle.load(f)
if __name__=="__main__":
 o,R,S=read(sys.argv[1]);
 for k,img in o["images"].items():cv2.imwrite(f"dev/{k}.jpg",img[:,:,::-1],[1,94]);
 for k,t in R.items():print(k,(t[:3,3]*1000).round(2),(t[:3,2] if k.startswith("ball") else t[:3,0]).round(2),S[k]);
