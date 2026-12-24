"""Winter HOME. J5 is commanded at 90 degrees. Other axes retain the 18 Dec RTDE median."""
import numpy as np
from scipy.spatial.transform import Rotation
HOME_Q = np.array([1.5708012580871582,-1.5707510274699708,1.5707791487323206,1.178095980281494,np.pi/2,3.141582489013672])
HALF = np.deg2rad([67.5, 180., 180.])
LOW = np.r_[np.full(3, -2*np.pi), HOME_Q[3:] - HALF]
HIGH = np.r_[np.full(3, 2*np.pi), HOME_Q[3:] + HALF]
NAMES = ('left','front','floor','right','rear','ceiling')

def envelope():
    from .model import TABLE, STAND, table_pose
    T = table_pose()
    top = (np.array(STAND['working_surface'][0]['vertices']) - T[:3,3]) @ T[:3,:3]
    base = -T[:3,3] @ T[:3,:3]
    return T, np.array([top[:,0].min(),top[:,1].min(),0.]), np.array([top[:,0].max(),base[1]+.700,1.300])

def slabs():
    # 6 planar half-spaces for robot queries ONLY. The outer box faces at
    # >= 4 m lie beyond the reachable volume of all links and attachments.
    T, low, high = envelope()
    for i,name in enumerate(NAMES):
        a = i % 3
        c = np.zeros(3)
        c[a] = (low[a]-2 if i<3 else high[a]+2)
        size = np.full(3,8.0)
        size[a] = 4.
        yield 'limit_'+name,dict(type='box',size=size, p=T[:3,3]+T[:3,:3]@c,
                               q=Rotation.from_matrix(T[:3,:3]).as_quat())
