from sorbonne.model import RIG,cameras,last,fk
from sorbonne_control.station import DELAYS
def profile():
    return {k:dict(size=v['size'],K=v['K'],D=v['D'],parent=v['parent'],T_parent_optical=v['T_parent_optical'],delay=DELAYS[k],depth_size=v['size'],depth_aligned_to_rgb=True,depth_scale=1.0) for k,v in RIG.items() if k in DELAYS}
def extrinsics(q,key):
    return cameras(last(fk(q,0)))[key]
