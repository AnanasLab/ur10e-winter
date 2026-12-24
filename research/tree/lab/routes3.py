from motion import Routes, Q0, WIDTH, times, clear, possible, wrap
from numpy.linalg import norm
import numpy as np
RADIUS = .150


def mm(v):
    return np.rint(np.asarray(v)*1000).astype(int).tolist()


def size(gift):
    p,sz,theta,area=gift
    return np.clip(.46*sz.mean(),.036,.068)


def proposals(gifts, tree, side, occupied, tried):
    for i,(p,sz,theta,area) in enumerate(gifts):
        dist = norm(p-tree)
        if side*p[0]<.032 or dist<.212 or sz.min()<.044 or sz.min()>.15:continue
        if min([norm(p-q) for q in tried]+[1])<.057:continue
        obstacles = [(a[0],size(a)) for j,a in enumerate(gifts) if j!=i]+occupied
        if any(norm(p-q)<.063 for q,r in obstacles):continue
        fill = area*.002**2 / sz.prod()
        lead = np.clip(sz.min()*.34+.029,.051,.069)
        if fill<.69:lead -= .006
        radius=size(gifts[i])
        for deg in (-36,13,64,-26,24,76,-47,2,53,-15,37,85,-6,45,30,-32,7,59):
            rad = np.deg2rad(deg)
            u = np.array([side*np.cos(rad),np.sin(rad)])
            goal = tree + (RADIUS-.017)*u
            d = (goal-p)/norm(goal-p)
            b = goal - d*lead
            if norm(b-tree)<.175:continue
            # Estimate how far the back of this contour extends along the push.
            h=np.array([np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))]);c=abs(h@d)
            ext=(c*sz[0]+np.sqrt(max(0,1-c*c))*sz[1])*.5
            distance = np.clip(ext+.027-.03*max(0,.95-fill),.070,.124)
            avail = min(((np.array([.639,.254])+np.sign(d)*p)/np.maximum(abs(d),1e-6)))
            if avail<distance-.019:continue
            a = p - d*min(avail,distance)
            if norm(b-a)<.063:continue
            margin = .08
            for pos,r in obstacles:
                closest = a+np.clip(d@(pos-a),0,d@(goal-a))*d
                gap=norm(closest-pos)-r-(.038 if d@(pos-p)<-.035 else radius)
                margin = min(margin,gap)
            if margin<-.007:continue
            cost = (.38*dist + .31*(1+u@d) + .002*min(abs(deg-v) for v in (-36,13,64))
                    + .28*max(0,sz.max()/sz.min()-1.53)+3*max(0,.023-margin)
                    + .11*max(0,.77-fill)+max(0,distance-avail)*4)
            yield cost,p,goal,a,b,radius


def choose(routes, gifts, tree, side, occupied, tried):
    opts = sorted(proposals(gifts,tree,side,occupied,tried),key=lambda c:c[0])
    for cost,p,goal,a,b,radius in opts:
        for opt,way in possible(routes,a,b,side,tree):
            q = wrap(routes,way,side,tree)
            print('PLAN',mm(p),mm(goal),mm(a),mm(b),opt,'time',round(times(q)[-1],1),flush=True)
            return q,p,goal,radius
