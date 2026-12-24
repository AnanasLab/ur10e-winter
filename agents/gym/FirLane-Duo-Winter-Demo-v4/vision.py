"""Calibrated RGB observations in the plane of the table (m)."""
from itertools import combinations
from typing import NamedTuple
from numpy.linalg import norm
import cv2 as cv
import numpy as np
import sdk

cv.setNumThreads(1)
SPEC = sdk.specification()
TABLE = SPEC['T_base_table']
GRID = .002
Y, X = np.mgrid[-.276:.274:GRID, -.656:.656:GRID].astype(np.float32)
XY = np.dstack((X, Y))
UV = np.indices(X.shape,dtype=np.float32)[::-1].transpose(1,2,0).copy()/4


class View:
    def __init__(self, obs, name):
        frame = obs['frames'][name]
        self.im = obs['images'][name]
        self.K = np.array(frame['K'])
        self.D = np.array(frame['D'], float)
        cam = np.linalg.inv(TABLE) @ frame['T_base_camera']
        self.P = np.linalg.inv(cam)

    def px(self, xyz):
        return cv.projectPoints(np.array(xyz, dtype=float).reshape(-1, 3), self.P[:3, :3],
                                self.P[:3, 3], self.K, self.D)[0].reshape(-1, 2)

    def top(self, z=.043):
        # Evaluate a dense, smoothly distorted warp on a 4-cell lattice.
        pts = np.dstack((XY, X*0 + z))[::4,::4]
        coarse = self.px(pts).reshape(pts.shape[:2]+(2,)).astype('f')
        uv = cv.remap(coarse, UV, None, cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        return cv.remap(self.im, uv, None, cv.INTER_LINEAR)


class Axis(NamedTuple):
    xy: np.ndarray
    height: float
    error: float    # planning allowance (m), not a statistical guarantee
    views: str


def leader(v):
    # Search a broad central strip of table, not a crop around one tip height.
    # Exclude table parcels; allow the crown to reach the edge of the frame.
    region = v.px([[x, y, z] for x in (-.32,.32) for y in (-.24,.22) for z in (.14,.78)])
    x0,y0 = np.maximum(0, region.min(0).astype(int))
    x1,y1 = np.minimum(v.im.shape[1::-1], region.max(0).astype(int))
    if x1-x0 < 20 or y1-y0 < 20:
        return
    scale = v.K[0,0]/650
    im = v.im[y0:y1,x0:x1]
    stride = 2 if scale > 1.5 else 1
    r,g,b = im[::stride,::stride].astype('f').transpose(2,0,1)
    green = (g-r > np.maximum(5., .05*g)) & (g-b > np.maximum(5.,.08*g)) & (g>15)
    n,l,st,_ = cv.connectedComponentsWithStats(cv.morphologyEx(
        green.astype('uint8'), cv.MORPH_CLOSE, np.ones((7,7),'uint8')))
    if n<2:
        return
    j = 1+st[1:,4].argmax()
    if st[j,4] < 4000 or st[j,3] < 82:
        return
    y,x = np.where((l==j)&green)
    if len(y)<1500 or y.min()<2:
        return
    band = x[y < y.min()+16]
    u = np.median(x[y < y.min()+20])
    if min(u,l.shape[1]-1-u)<8 or len(band)<8:
        return
    tip = np.array([x0+stride*u,y0+stride*float(y.min())])
    spread = np.percentile(abs(band-u),75)*stride/scale
    if spread>35:
        return
    ray = cv.undistortPoints(tip.reshape(1,1,2),v.K,v.D).ravel()
    d = v.P[:3,:3].T @ np.r_[ray,1.]
    d /= norm(d)
    return -v.P[:3,:3].T @ v.P[:3,3], np.eye(3)-np.outer(d,d), min(.009,.002+.00022*spread)


def treetop(obs, trace=False):
    """Triangulate green leader rays, rejecting inconsistent/parallel views."""
    rays={}
    for key in ('left','right','shoulder_down'):
        frame=obs['frames'].get(key)
        if not frame or frame.get('T_base_camera') is None or obs['images'].get(key) is None:
            continue
        hit=leader(View(obs,key))
        if hit is not None:
            rays[key]=hit
    solutions=[]
    for n in range(2,len(rays)+1):
        for names in combinations(rays,n):
            origins,A,noise=map(np.array,zip(*(rays[k] for k in names)))
            H=A.sum(0)
            if np.linalg.eigvalsh(H)[0]<.10:
                continue
            p=np.linalg.solve(H,np.einsum('ijk,ik->j',A,origins))
            residual=norm(np.einsum('ijk,ik->ij',A,p-origins),axis=1)
            # mm-level image noise, crown asymmetry and ray intersection geometry
            gain=np.sqrt(np.linalg.eigvalsh(np.linalg.inv(H)[:2,:2])[-1])
            error=.004+gain*np.hypot(noise.mean(),residual.max())
            if trace: print('RAYS', names, (1000*p).round(2), (1000*residual).round(2),round(error*1000,1))
            if (abs(p[0])<.32 and abs(p[1])<.24 and .12<p[2]<min(origins[:,2])
                    and residual.max()<.013 and error<.024):
                solutions.append((error-.010*n,p,error,''.join(k[0] for k in names)))
    if not solutions:
        return
    _,p,e,names=min(solutions,key=lambda s:s[0])
    if len(names)==2 and any(norm(other[:2]-p[:2]) > e+err for _,other,err,_ in solutions):
        return
    return Axis(p[:2],p[2],e,names)


def mask(im, tree, side=0):
    a = im.astype('f')
    # Normalise the local median to the same mildly blue-grey scale in all
    # views. The chromatic residual is relative to that median, not a pixel
    # code for a particular parcel. Preserve room for highlights.
    sample = a[::4, ::4][X[::4, ::4]*side >= 0]
    bg = np.median(sample, axis=0)
    gain = np.clip(np.array([74, 89, 105])/np.maximum(bg, 1), .55, 1.9)**.7
    bg *= gain
    a *= gain
    white = np.percentile(sample, 99.6, axis=0)*gain
    # Correct for cast in specular reflections; only if a highlight is present.
    neutral = white/max(white.mean(), 1) if white.min() > 1.45*bg.mean() else np.ones(3)
    white_spread = np.ptp(a/np.maximum(neutral, .4), axis=2)
    grey = a.mean(2)
    fg = np.abs(a - grey[..., None]*bg/max(bg.mean(), 1)).max(2) > 7.8
    bright = grey > 1.26*bg.mean()
    keep = (a.max(2) > .60*bg.max()) & ((grey < 1.84*bg.mean()) | (white_spread > 15))
    keep &= (a.min(2) < 2.32*bg.mean()) | (white_spread > 20)
    # Neutral saturated plateaus on glossy table are not solid objects.
    # Recover small white areas by closing gaps between wrapping marks.
    keep &= (im.min(2) < max(1.55*sample.mean(), .89*255)) | (np.ptp(im,axis=2)>11)
    keep &= (X*side > -.1) & (abs(X) < .646) & (abs(Y) < .262) & (np.hypot(X - tree[0], Y - tree[1]) > .145)
    m = ((fg | bright) & keep).astype('uint8')
    m = cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((3, 3), 'uint8'))
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    cv.drawContours(m, cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
    return m


def divide(a, xy):
    pts = xy[a > 0]
    p, d, r = cv.minAreaRect(pts)
    if max(d) < .156 and min(d) < .144 or max(d) < .203 and min(d) < .112 and len(pts)*GRID**2 > .718*np.prod(d):
        yield pts
        return
    dist = cv.distanceTransform(np.pad(a, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    # Peaks separated by at least the width of a small box. Grow regions from cores.
    seeds = []
    core = dist.copy()
    while True:
        idx = np.unravel_index(core.argmax(), core.shape)
        if core[idx] < 8:
            break
        p = xy[idx]
        # Do not split a long ridge into two presents. Adjacent parcels usually
        # have a narrow neck between the two inscribed discs.
        for k in seeds:
            y, x = np.rint(np.linspace(k, idx, 17)).astype(int).T
            if dist[y, x].min() > .72*dist[idx]:
                break
        else:
            seeds.append(idx)
        core[((xy - p)**2).sum(2) < .082**2] = 0
    if len(seeds) < 2:
        if dist.max() > 10:
            # Trim very thin protrusions (specular reflection or shadow).
            core = (dist > dist.max()*.64).astype('uint8')
            yield xy[(a > 0) & (cv.distanceTransform(1 - core, cv.DIST_L2, 5) < .97*dist.max())]
        return
    seeds = [xy[k] for k in seeds]
    delta = ((pts[:, None] - np.array(seeds))**2).sum(2)
    for i, p in enumerate(seeds):
        z = pts[(delta.argmin(1) == i) & (delta[:, i] < .088**2)]
        if len(z) > 490:
            yield z


def boxes(m, im):
    n, label, st, _ = cv.connectedComponentsWithStats(m)
    for j in np.flatnonzero(st[1:, 4] > 525) + 1:
        x, y, w, h, area = st[j]
        a = (label[y:y + h, x:x + w] == j).astype('uint8')
        for pts in divide(a, XY[y:y + h, x:x + w]):
            c, d, r = cv.minAreaRect(pts)
            if min(d) < .041 or max(d) < .059 or max(d) > .205 or min(d) > .138:
                continue
            p = np.mean(pts, axis=0)*.55 + .45*np.array(c)
            ix = np.rint((pts - XY[0, 0])/GRID).astype(int)
            col = im[ix[:, 1], ix[:, 0]].astype('f')
            if np.std(col - col.mean(axis=1, keepdims=True), axis=0).mean() < 2.3:
                continue
            yield p, np.array(d), r, len(pts)


def find_gifts(im, tree, side):
    """Return (centre XY, oriented sides, heading in degrees, area in cells)."""
    m = mask(im, tree, side)
    return [g for g in boxes(m, im) if g[0][0]*side > .065 and np.linalg.norm(g[0] - tree) > .218]


def bright_boxes(obs, wrist, im, side, tree):
    """Recover saturated tops only with a corresponding bright patch in another
    view. Search the SDK height range, not a homography of the bare table."""
    lights = (im.min(2) > 205) & (X*side>.065) & (abs(Y)<.257) & (abs(X)<.637)
    m=cv.morphologyEx(lights.astype('uint8'),cv.MORPH_CLOSE,np.ones((4,4),'uint8'))
    n,label,st,_=cv.connectedComponentsWithStats(m)
    for i in np.flatnonzero(st[1:,4]>570)+1:
        x,y,w,h,area=st[i]
        pts=XY[y:y+h,x:x+w][label[y:y+h,x:x+w]==i]
        centre,sizes,r=cv.minAreaRect(pts)
        z=np.array(sizes)
        if min(z)<.047 or max(z)>.2 or min(z)>.13 or area*GRID**2 < .42*z.prod():continue
        c=np.array(centre)
        # A saturated rectangle can be a reflection even when the second
        # camera sees light there too. Require actual texture at the centre.
        centre_patch = patch(im,c,.020).astype(float)
        if np.percentile(centre_patch,90)-np.percentile(centre_patch,10) < 14:continue
        if norm(c-tree)<.219:continue
        src=np.linalg.inv(wrist.P)[:3,3]
        best=(.0,None)
        for name in ('shoulder_down','left' if side>0 else 'right'):
            if name not in obs['frames']:continue
            v=View(obs,name)
            sample=pts[::max(1,len(pts)//120)]
            heights=np.arange(.025,.100,.01)
            f=(src[2]-heights)/(src[2]-.043)
            p=src[:2]+(sample-src[:2])*f[:,None,None]
            uv=v.px(np.dstack((p,heights[:,None]+np.zeros(p.shape[:2])))).reshape(p.shape)
            col=cv.remap(v.im,uv.astype('f'),None,cv.INTER_LINEAR)
            score=(col.mean(2)>168).mean(1)
            if score.max()>best[0]:best=(score.max(),f[score.argmax()])
        if best[0]>2/3:
            yield src[:2]+(c-src[:2])*best[1],z*best[1],r,area


def look(obs, tree, side, revisit=False):
    wrist=View(obs,'wrist')
    im=wrist.top()
    result=find_gifts(im,tree,side)
    if revisit:
        # Allow isolated parcels just outside the scoring circle. Never
        # blindly press into the canopy or approach a green branch.
        for item in boxes(mask(im,tree,side),im):
            p,d,_,n=item
            if p[0]*side<.06 or not .182<norm(p-tree)<=.218:continue
            pix=patch(im,p,.021).astype(float)
            if np.mean((pix[:,:,1]>pix[:,:,0]*1.12)&(pix[:,:,1]>pix[:,:,2]*1.12))>.30:continue
            if min(d)>.122 or max(d)>.158 or n*GRID**2 < .50*d.prod():continue
            result.append(item)
    for box in bright_boxes(obs,wrist,im,side,tree):
        if not any(norm(box[0]-p)<.055 and d.prod()>.8*box[1].prod() for p,d,*_ in result):
            result=[g for g in result if norm(g[0]-box[0])>max(.061,.48*box[1].max())]
            result.append(box)
    return result


def patch(image, p, radius):
    n = round(radius/GRID)
    x, y = np.rint((p - XY[0, 0])/GRID).astype(int)
    return image[max(y - n, 0):y + n, max(x - n, 0):x + n]


def changed(a, b):
    return cv.absdiff(a, b).max(2) > 22


def recheck(previous, current, tree, side, gifts, source, goal):
    prev = View(previous, 'wrist').top()
    im = View(current, 'wrist').top()
    diff = changed(prev, im)
    found = look(current, tree, side)
    others = [g for g in gifts if np.linalg.norm(g[0] - source) > .055]
    for gift in others:
        p, d, *_ = gift
        if patch(diff, p, .4*d.mean()).mean() > .32:
            print('NEIGHBOR changed', np.rint(p*1000).astype(int).tolist(), flush=True)
        elif d.max() > .141:
            # A stationary long box should not split when a glint appears at one end.
            found = [g for g in found if np.linalg.norm(g[0] - p) > .48*d.max()]
            found.append(gift)

    # A slipped parcel is still on the open table. Look for an unmatched
    # contour along the stroke with a changed patch and similar wrapping.
    route = goal - source
    candidates = []
    for p, *_ in found:
        if np.linalg.norm(p - tree) < .21 or any(np.linalg.norm(p - q) < .058 for q, *_ in others):
            continue
        t = np.clip((p - source) @ route/(route @ route), 0, 1)
        if np.linalg.norm(p - source - t*route) > .125 or patch(diff, p, .036).mean() < .32:
            continue
        # Compare wrapping, allowing a cast from shade or a reflected light.
        a, b = [np.percentile(patch(img, x, .036), [25, 50, 75], axis=(0, 1))
                for img, x in ((prev, source), (im, p))]
        delta = a - b
        if np.mean(abs(delta - .75*delta.mean())) < 28:
            candidates.append(p)
    return found, candidates[0] if len(candidates) == 1 else None


def disturbed(a, b, p, goal):
    old, new = [View(o, 'wrist').top() for o in (a, b)]
    diff = changed(old, new)
    return any(patch(diff, x, .066).mean() > .30 for x in np.linspace(p, goal, 6))


def side_map(obs, side):
    key='left' if side>0 else 'right'
    if key not in obs['frames']:return None
    v = View(obs,key)
    return v.top(0)


def changes(a, b):
    # A moved object has changed the static view. At the low edge, z=0.
    rgb = b.astype('f')
    r, g, l = rgb.transpose(2, 0, 1)
    diff = cv.absdiff(a, b).max(2)
    fg = (diff > 16) & (rgb.max(2) > 30) & ((g < 1.17*r) | (g < 1.18*l) | (g > 55) | (l > 1.3*r))
    fg &= (np.ptp(rgb, axis=2) > 12) | (rgb.min(2) > 65)
    f = cv.morphologyEx(fg.astype('uint8'), cv.MORPH_CLOSE, np.ones((6, 6), 'uint8'))
    return cv.morphologyEx(f, cv.MORPH_OPEN, np.ones((4, 4), 'uint8')).astype('f')


def locate(mask, approx, radius, obstacles, scale):
    # Local disc minus its halo; weak peaks are not a measurement.
    k = np.rint((approx - XY[0, 0])/GRID).astype(int)
    e = 102
    sl = tuple(slice(max(0, i - e), i + e) for i in k[::-1])
    m = mask[sl]
    grid = XY[sl]
    d2 = ((grid - approx)**2).sum(2)
    radius = np.clip(radius, .034, .064)

    def disk(size):
        n = round(size/GRID)
        a, b = np.ogrid[-n:n + 1, -n:n + 1]
        v = (a*a + b*b <= n*n).astype('f')
        return cv.filter2D(m, -1, v/v.sum(), borderType=cv.BORDER_CONSTANT)

    a, b = disk(.99*radius), disk(1.47*radius)
    score = 1.8*a - b - .17*d2/scale**2
    for p, r, *_ in obstacles:
        score[((grid - p)**2).sum(2) < (.81*(r + radius))**2] = 0
    idx = np.unravel_index(score.argmax(), score.shape)
    if score[idx] > .33 and a[idx] > .34 and d2[idx] < .048**2:
        return grid[idx]
