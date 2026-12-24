"""Calibrated RGB observations in the plane of the table (m)."""
import cv2 as cv
import numpy as np
from sorbonne.model import RIG, table_pose

cv.setNumThreads(1)
TABLE = table_pose()
GRID = .002
Y,X = np.mgrid[-.276:.274:GRID,-.656:.656:GRID].astype(np.float32)
XY = np.dstack((X, Y))


class View:
    def __init__(self, obs, name):
        frame = obs['frames'][name]
        self.im = obs['images'][name]
        self.K = np.array(frame['K'])
        self.D = np.array(RIG[name]['D'], float)
        self.cam = np.linalg.inv(TABLE) @ frame['T_base_camera']
        self.P = np.linalg.inv(self.cam)

    def px(self, xyz):
        return cv.projectPoints(np.array(xyz,dtype=float).reshape(-1,3), self.P[:3,:3],
                                self.P[:3,3], self.K, self.D)[0].reshape(-1,2)

    def plane(self, uv, z):
        d = cv.undistortPoints(np.asarray(uv,float).reshape(-1,1,2), self.K, self.D).reshape(-1,2)
        ray = d @ self.cam[:3,:2].T + self.cam[:3,2]
        return (self.cam[:3,3] + ray * ((z-self.cam[2,3])/ray[:,2:]))[:,:2]

    def top(self, z=.043):
        uv = self.px(np.dstack((XY, X*0+z))).reshape(XY.shape).astype('f')
        return cv.remap(self.im, uv, None, cv.INTER_LINEAR)


def treetop(obs):
    """Triangulate the tip. Require a consistent upright tree, not a single blob."""
    P, uv = [], []
    for key in ('left','right'):
        v = View(obs, key)
        corners = v.px([[x,y,z] for x in (-.14,.14) for y in (-.14,.015) for z in (.41,.68)])
        x0,y0 = np.maximum(0,corners.min(0).astype(int))
        x1,y1 = corners.max(0).astype(int)
        r,g,b = v.im[y0:y1,x0:x1].astype('f').transpose(2,0,1)
        green = (g>1.055*r)&(g>1.09*b)&(g>15)
        n,l,st,_ = cv.connectedComponentsWithStats(cv.morphologyEx(green.astype('uint8'),cv.MORPH_CLOSE,np.ones((9,9),'uint8')))
        if n<2 or st[1:,4].max()<.045*g.size:return
        y,x = np.where((l==1+st[1:,4].argmax())&green)
        tip = np.array([x0+np.median(x[y<y.min()+16]),y0+y.min()])
        uv.append(cv.undistortPoints(tip.reshape(1,1,2),v.K,v.D))
        P.append(v.P[:3])
    h = cv.triangulatePoints(*P,*uv).ravel()
    p = h[:3]/h[3]
    if .59 < p[2] < .68 and abs(p[0])<.14 and -.14<p[1]<.005:return p[:2]


def mask(im,tree):
    # Use the dominant table colour, suppress cast shadows and clipped highlights.
    a = im.astype('f')
    bg = np.median(a[::4,::4],axis=(0,1))
    fg = np.abs(a-a.mean(2,keepdims=True)*bg/bg.mean()).max(2)>7.7
    bright = a.mean(2) > 1.25*bg.mean()
    keep = (a.max(2) > .60*bg.max()) & ((a.min(2) < 207)|(np.ptp(a,axis=2)>19))
    keep &= (np.ptp(a,axis=2)>14) | (a.mean(2)<165)
    keep &= (abs(X)<.646)&(abs(Y)<.262)&(np.hypot(X-tree[0],Y-tree[1])>.135)
    m = ((fg|bright)&keep).astype('uint8')
    m = cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((3,3),'uint8'))
    m = cv.morphologyEx(m,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    cv.drawContours(m,cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
    return m


def regions(m):
    n,label,st,_ = cv.connectedComponentsWithStats(m)
    for j in np.flatnonzero(st[1:,4]>480)+1:
        x,y,w,h,area = st[j]
        a = (label[y:y+h,x:x+w]==j).astype('uint8')
        xy = XY[y:y+h,x:x+w]
        dist = cv.distanceTransform(np.pad(a,1),cv.DIST_L2,5)[1:-1,1:-1]
        n,l,st2,c = cv.connectedComponentsWithStats((dist>11).astype('uint8'))
        seeds = np.flatnonzero(st2[1:,4]>42)+1
        if len(seeds)<2:
            if dist.max()>9.5:yield xy[a>0]
            continue
        d = np.stack([cv.distanceTransform((l!=k).astype('uint8'),cv.DIST_L2,5) for k in seeds])
        for k,r in enumerate(d):
            yield xy[(a>0)&(d.argmin(0)==k)&(r<19)]


def boxes(m):
    for pts in regions(m):
        p,d,r = cv.minAreaRect(pts)
        if min(d)<.041 or max(d)>.205:continue
        yield np.array(p),np.array(d),r,len(pts)
