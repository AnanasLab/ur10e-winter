"""Plane-sweep stereo for flat box tops from calibrated views."""
import numpy as np, cv2 as cv
from numpy.linalg import norm
from vision import View,GRID

def height(o,p,half=.024,trace=False):
    v=View(o,'wrist');orig=np.linalg.inv(v.P)[:3,3]
    h=np.arange(.012,.192,.002)
    delta=np.mgrid[-half:half:.003,-half:half:.003].reshape(2,-1).T
    C=orig[:2]+(h[:,None]-orig[2])/(.043-orig[2])*(p-orig[:2])
    xyz=np.dstack((C[:,None]+delta[None],h[:,None]+np.zeros((1,len(delta)))))
    def samples(cam):
        uv=cam.px(xyz).astype('f').reshape(xyz.shape[:2]+(2,))
        rgb=cv.remap(cam.im,uv,None,cv.INTER_LINEAR).astype('f')
        a=(rgb-rgb.mean(axis=1,keepdims=True)).reshape(len(h),-1)
        return a/np.maximum(8*np.sqrt(a.shape[1]),norm(a,axis=1,keepdims=True))
    ref=samples(v); scores=[]
    for key in (('left' if p[0]>0 else 'right'),'shoulder_down',('right' if p[0]>0 else 'left')):
        if key not in o['frames']:continue
        a=samples(View(o,key));corr=(a*ref).sum(axis=1)
        if trace:print(key,round(1000*h[corr.argmax()]),round(float(corr.max()),2),end='; ')
        scores.append(corr)
    if len(scores)<1:return
    conf=np.sort(scores,axis=0)[::-1]; conf=conf[0]+(.5*conf[1] if len(scores)>1 else 0)
    j=conf.argmax()
    return C[j],h[j],float(conf[j]),float(conf[j]-max(conf[abs(h-h[j])>.009]))

from motion import ik,tool,clear,guarded,WIDTH,target,INV,fk,SPEC
from sorbonne_control.control import poses as geom

class Widths:
    def __init__(self,g,*ws):self.g=g;self.ws=ws
    def fail(self,q):
        for w in self.ws:
            x=target(q[0],w)
            for b in q[1:]:
                y=target(b,w)
                if self.g.guard.path(x,y):return True
                x=y
        return False


def flat(o,gifts,driver):
    out=[]
    for i,(p,d,r,n) in enumerate(gifts):
        if n*GRID**2 < .87*d.prod():continue
        driver.pulse()
        hit=height(o,p)
        if not hit:continue
        c,h,strength,margin=hit
        if strength<.90 or margin<.20 or not .026<=h<=.100:continue
        # minor axis of the oriented rectangle; subtract projected wall
        # width conservatively, then verify actual closure after picking.
        t=np.deg2rad(r+90*(d[0]>d[1]));u=np.array([np.cos(t),np.sin(t)])
        out.append((i,c,d.min(),d.max(),h,u))
    return out


def route(g,side,tree,top,base,gifts,driver):
    i,p,w,length,h,u=top;j,b,bw,bl,bh,_=base
    if i==j or not .068<w<.113 or length>.143 or w>bw+.013 or length>bl+.025:return
    if bh+.5*h>SPEC['rules']['gift_height_m'][1]-.014 or bh+h>.103:return
    if min(norm(p-tree),norm(b-tree))<.287:return
    opening=min(.139,w+.027);closed=w-.021
    if any(norm(p-q)<.51*d.max()+.078 for k,(q,d,*_) in enumerate(gifts) if i!=k):return
    # guard the fingers even if the package is narrower than its image
    f=geom(target(g.look[side],closed));dz=-(np.linalg.inv(f['tcp'])@f['left_inner_finger_pad'])[2,3]
    z=max(.044-dz,.012)
    if h<.030 or dz+z-.0325>h-.015:return
    for sgn in (1,-1):
        driver.pulse()
        R=tool(sgn*np.array([u[1],-u[0]]));pad=.00174*sgn*u
        pts=[np.r_[p-pad,k] for k in (.166,.068,z)]
        pts+= [np.r_[p-pad,k] for k in (.066,.166)]
        pts+= [np.r_[xy-pad,.166] for xy in np.linspace(p,b,1+int(np.ceil(norm(b-p)/.06)))[1:]]
        pts+= [np.r_[b-pad,k] for k in (bh+.064,bh+z+.007,bh+.064,.166)]
        q,ok=ik(pts,R)
        if not ok.all() or abs(np.diff(q,axis=0)).max()>1.:continue
        q=np.vstack((g.look[side],q,g.look[side]))
        if clear(q,tree)<.020:continue
        if any(g.guard.path(target(q[k],closed),target(q[k],opening)) for k in (3,-4)):continue
        paths=[]
        for path,ws in [(q[:4],[opening]),(q[3:-3],[closed,w+.005]),(q[-4:],[opening])]:
            lim=Widths(g,*ws)
            if lim.fail(path):break
            steps=guarded(lim,path)
            if steps is None:break
            paths.append(steps)
        if len(paths)==3 and not Widths(g,opening).fail(paths[0][::-1]):return paths,opening,closed,w


def stackplan(o,gifts,driver,g,side,tree):
    boxes=flat(o,gifts,driver)
    for base in sorted(boxes,key=lambda x:-x[2]*x[3]):
        for top in boxes:
            plan=route(g,side,tree,top,base,gifts,driver)
            if plan:return top,base,plan
