import sys,pickle,numpy as np, cv2 as cv
from pathlib import Path
T=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(T/__import__('os').getenv('PROJ','proj')))
from vision import *
def load(i, names=('wrist','left','right')):
    r=T/'frames'/str(i)
    o=pickle.load(open(r/'obs.pkl','rb'))
    o['images']={k:cv.imread(str(r/(k+'.png')))[:,:,::-1].copy() for k in names}
    return o,pickle.load(open(r/'eval.pkl','rb'))

def gt(m,truth,draw=True):
    m=m.copy()
    for k,s,t in truth:
        p=t[:2,3];uv=np.rint((p-XY[0,0])/GRID).astype(int);cv.drawMarker(m,uv,(255,0,180),cv.MARKER_CROSS,12,1)
        if not draw:continue
        if k=='tree':cv.circle(m,uv,100,(255,130,0),1);continue
        poly=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.array(s[:2])/2@t[:2,:2].T+p
        cv.polylines(m,[np.rint((poly-XY[0,0])/GRID).astype('i')],True,(255,180,0),1)
    return m
if __name__=='__main__':
 for i in sys.argv[1:]:
    o,truth=load(i,('wrist','left','right','shoulder_down'))
    m=[View(o,k).top() for k in o['images']]
    cv.imwrite('lab/map'+i+'.png',np.vstack([np.hstack([a,gt(a,truth)]) for a in m])[:,:,::-1])

def scan(i,side,o=None):
    from motion import perch
    from rig import extrinsics
    if o is None:o,_=load(i,())
    o=dict(o,frames=o['frames'].copy(),images=o['images'].copy())
    o['frames']['wrist']=dict(o['frames']['wrist'],T_base_camera=extrinsics(perch(side),'wrist'))
    o['images']['wrist']=cv.imread(str(T/'frames'/str(i)/("wide"+str(side)+'.png')))[:,:,::-1].copy()
    return o
