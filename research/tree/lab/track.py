import cv2 as cv
import numpy as np
from numpy.linalg import norm
from vision import View, X,Y,XY,GRID


def side_map(obs,side):
    v = View(obs, 'left' if side>0 else 'right')
    return v.top(0)


def tracking(base, cur, side):
    # A moved object has changed the static view. At the low edge, z=0.
    a,b = base[side], side_map(cur,side)
    rgb = b.astype('f')
    r,g,l = rgb.transpose(2,0,1)
    diff = cv.absdiff(a,b).max(2)
    fg = (diff>16)&(rgb.max(2)>30)&((g<1.17*r)|(g<1.18*l)|(g>55)|(l>1.3*r))
    fg &= (np.ptp(rgb,axis=2)>12)|(rgb.min(2)>65)
    f = cv.morphologyEx(fg.astype('uint8'),cv.MORPH_CLOSE,np.ones((6,6),'uint8'))
    return cv.morphologyEx(f,cv.MORPH_OPEN,np.ones((4,4),'uint8')).astype('f')


def locate(mask, approx, radius=.052, scale=.053):
    k = np.rint((approx-XY[0,0])/GRID).astype(int)
    e = 102
    sl = tuple(slice(max(0,i-e),i+e)for i in k[::-1])
    m = mask[sl]
    grid = XY[sl]
    d2 = ((grid-approx)**2).sum(2)
    radius = np.clip(radius,.034,.064)
    def disk(size):
        n=round(size/GRID)
        a,b = np.ogrid[-n:n+1,-n:n+1]
        v = (a*a+b*b<=n*n).astype('f')
        return cv.filter2D(m,-1,v/v.sum(),borderType=cv.BORDER_CONSTANT)
    a,b=disk(.99*radius),disk(1.47*radius)
    score = 1.8*a-b - .17*d2/scale**2
    idx = np.unravel_index(score.argmax(),score.shape)
    if score[idx]>.33 and a[idx]>.34 and d2[idx]<.075**2:return grid[idx],score[idx]
