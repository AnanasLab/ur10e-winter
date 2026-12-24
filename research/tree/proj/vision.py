"""Calibrated RGB observations in the plane of the table (m)."""
import cv2 as cv
import numpy as np
from sorbonne.model import RIG, table_pose

cv.setNumThreads(1)
TABLE = table_pose()
GRID = .002
Y, X = np.mgrid[-.276:.274:GRID, -.656:.656:GRID].astype(np.float32)
XY = np.dstack((X, Y))


class View:
    def __init__(self, obs, name):
        frame = obs['frames'][name]
        self.im = obs['images'][name]
        self.K = np.array(frame['K'])
        self.D = np.array(RIG[name]['D'], float)
        cam = np.linalg.inv(TABLE) @ frame['T_base_camera']
        self.P = np.linalg.inv(cam)

    def px(self, xyz):
        return cv.projectPoints(np.array(xyz, dtype=float).reshape(-1, 3), self.P[:3, :3],
                                self.P[:3, 3], self.K, self.D)[0].reshape(-1, 2)

    def top(self, z=.043):
        uv = self.px(np.dstack((XY, X*0 + z))).reshape(XY.shape).astype('f')
        return cv.remap(self.im, uv, None, cv.INTER_LINEAR)


def treetop(obs):
    """Estimate the trunk XY from stereo tip position and a plausible tip height."""
    P, uv = [], []
    for key in ('left', 'right'):
        v = View(obs, key)
        corners = v.px([[x, y, z] for x in (-.14, .14) for y in (-.14, .015) for z in (.41, .68)])
        x0, y0 = np.maximum(0, corners.min(0).astype(int))
        x1, y1 = corners.max(0).astype(int)
        r, g, b = v.im[y0:y1, x0:x1].astype('f').transpose(2, 0, 1)
        green = (g > 1.055*r) & (g > 1.09*b) & (g > 15)
        n, l, st, _ = cv.connectedComponentsWithStats(
            cv.morphologyEx(green.astype('uint8'), cv.MORPH_CLOSE, np.ones((9, 9), 'uint8')))
        if n < 2 or st[1:, 4].max() < .045*g.size:
            return
        y, x = np.where((l == 1 + st[1:, 4].argmax()) & green)
        tip = np.array([x0 + np.median(x[y < y.min() + 16]), y0 + y.min()])
        uv.append(cv.undistortPoints(tip.reshape(1, 1, 2), v.K, v.D))
        P.append(v.P[:3])
    h = cv.triangulatePoints(*P, *uv).ravel()
    p = h[:3]/h[3]
    if .59 < p[2] < .68 and abs(p[0]) < .14 and -.14 < p[1] < .005:
        return p[:2] + [.004, -.002]


def mask(im, tree, side=0):
    a = im.astype('f')
    # Balance the table and find the local colour of specular highlights.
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
            if min(d) < .039 or max(d) < .059 or max(d) > .205:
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
    return [g for g in boxes(m, im) if g[0][0]*side >= 0 and np.linalg.norm(g[0] - tree) > .2]


def look(obs, tree, side):
    return find_gifts(View(obs, 'wrist').top(), tree, side)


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
    found = find_gifts(im, tree, side)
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
    v = View(obs, 'left' if side > 0 else 'right')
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
