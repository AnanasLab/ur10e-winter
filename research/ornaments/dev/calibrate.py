from sorbonne_control.control import *
from sorbonne.model import table_pose
import itertools
np.set_printoptions(precision=7,suppress=True)
R=np.linalg.inv(table_pose()); p=poses(target(np.zeros(6),0.07))
with open("code/rigdata.py","w") as f:
 print("# Measured UR10e chain in table axes (metres) at q=0. Columns: axis, origin.\nimport numpy as np",file=f)
 for k,a in [("TABLE",table_pose()),("JOINTS",np.array([np.r_[(R@p[b[0]])[:3,:3]@b[-1],(R@p[b[0]])[:3,3]] for b in LINKS[1:7]])),("TIP",(R@p["tcp"])[:3]),("HOME",HOME[:6])]:
  print(k,"= np.array("+np.array2string(a,separator=", ",max_line_width=108,precision=9)+")",file=f)
for g in ARM["attachments"]:
 if g["body"] in list(p)[9:]+["tool0","wrist_3_link","wrist_2_link"]:
  x=np.linalg.inv(p["tcp"])@p[g["body"]]@mat(g["p"],g["q"])
  v=np.asarray(g["vertices"]) if "vertices" in g else np.array(list(itertools.product([-0.5,0.5],repeat=3)))*g["size"]
  y=(v@x[:3,:3].T+x[:3,3])*1000
  print(g["name"],y.min(0).round(1),y.max(0).round(1))
