"""Send the package a saved Isaac observation; stop at first trajectory. No simulator."""
from preflight import *
import numpy as np
import cv2 as cv
from sorbonne.model import table_pose, Q0
import time
class First(Exception):pass
class Camera:
 def __init__(self,index):
    p=s/'survey'/str(index); d=np.load(p/'obs.npz'); self.obs=dict(q=Q0,dq=np.zeros(6),gripper_width=.1,time=0.,tick=0,frames={},images={},image=0,q_image=Q0)
    for k in ['wrist','left','right','shoulder_down']:
        self.obs['frames'][k]=dict(capture=0,K=d['K'+k],T_base_camera=table_pose()@d[k]); self.obs['images'][k]=cv.imread(str(p/(k+'.png')))[:,:,::-1].copy()
 def call(self,op,**args):
    if op=='observe':
        self.obs['tick']+=50;self.obs['time']+=.4
        for f in self.obs['frames'].values():f['capture']=self.obs['time']-.12
        return self.obs.copy()
    if op=='send':
        if 'width' in args:self.obs['gripper_width']=args['width'];print('gripper',args['width'])
        else:print('arm',len(args['q']),args['t'][-1]);raise First()
    if op=='status':return dict(status='succeeded')
for j in sys.argv[2:]:
 with tempfile.TemporaryDirectory(dir=s) as d:
    root=P(d)/'project'; meta=validate(P(sys.argv[1]).read_bytes(),root)
    with Project(root) as proc:
        t=time.monotonic()
        try:proc.interact(Camera(int(j)));print('nothing to do')
        except First:print('OK',round(time.monotonic()-t,3))
