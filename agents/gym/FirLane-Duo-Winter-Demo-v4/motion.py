"""Cartesian targets, IK and swept motion in the measured table frame."""
import numpy as np
from numpy.linalg import norm
from sorbonne.model import fk, LINKS
import sdk
from sorbonne_control.control import Guard, target

SPEC = sdk.specification()
TABLE = SPEC['T_base_table']
Q0, LOW, HIGH = (SPEC[k] for k in ('home','low','high'))
INV = np.linalg.inv(TABLE)
Z = np.array([0., 0., 1.])
AXES = np.array([l[5] for l in LINKS[1:7]])


def tool(push, pitch=0., flip=1):
    p = np.array([*push, 0.])
    z = p*np.sin(pitch) - Z*np.cos(pitch)
    x = flip*np.cross(Z, p)
    return np.column_stack((x, np.cross(z, x), z))


def guess(p, r):
    # Nominal UR10e: elbow up, positive fifth joint, measured angular chart.
    z = r[:, :, 2]
    w = p - .3555*z
    a = np.arctan2(-w[:, 1], -w[:, 0]) - np.arcsin(.174/np.maximum(np.hypot(*w[:, :2].T), .174))
    u, v = -np.cos(a), -np.sin(a)
    t = np.arctan2(-z[:, 2], u*z[:, 0] + v*z[:, 1])
    e = np.arccos(np.clip(u*z[:, 1] - v*z[:, 0], -1, 1))
    axis = np.column_stack((-u*np.sin(t), -v*np.sin(t), -np.cos(t)))
    x, y, _ = np.einsum('ijk,ij->ki', r, -axis)
    f = np.arctan2(x, y)
    X = u*w[:, 0] + v*w[:, 1] + .1206*np.sin(t)
    Y = .181 - w[:, 2] - .1206*np.cos(t)
    L, M = .6126, .5715
    c = np.arccos(np.clip((X*X + Y*Y - L*L - M*M)/(2*L*M), -.999, .999))
    b = np.arctan2(Y, X) - np.arctan2(M*np.sin(c), L + M*np.cos(c))
    return np.column_stack((a, b, c, t - b - c, e, f))


def ik(points, rot):
    points = np.atleast_2d(points)
    pos = points @ TABLE[:3, :3].T + TABLE[:3, 3]
    R = np.broadcast_to(TABLE[:3, :3] @ rot, (len(pos), 3, 3))
    q = guess(pos, R)
    # Correct link tolerances with the calibrated geometric Jacobian.
    for _ in range(4):
        links = fk(q, 0)
        t = links['tcp']
        v = np.cross(t[:, :3, :3], R, axis=1).sum(2)*.5
        err = np.column_stack((pos - t[:, :3, 3], v))
        if abs(err).max() < 2e-6 or _ == 3:
            break
        a = np.stack([links[k[0]] for k in LINKS[1:7]], 1)
        w = (a[:, :, :3, :3] @ AXES[:, :, None])[..., 0]
        jt = np.concatenate((np.cross(w, t[:, None, :3, 3] - a[:, :, :3, 3]), w), 2)
        dq = np.linalg.solve(jt.transpose(0, 2, 1) @ jt + .000002*np.eye(6), err[:, :, None])
        q += np.clip((jt @ dq)[..., 0], -.15, .15)
    q[:, 5] %= 2*np.pi
    ok = (abs(err).max(1) < .00015) & (q >= LOW).all(1) & (q <= HIGH).all(1)
    return q, ok


WIDTH = .046


def times(q):
    # Measured turn limits and the TCP limit for a rest-to-rest cubic.
    a = np.linspace(0, 1, 33)[None, :, None]
    path = (q[:-1, None, :] + a*a*(3 - 2*a)*np.diff(q, axis=0)[:, None, :]).reshape(-1, 6)
    t = fk(path, 0)['tcp'][:, :3, 3].reshape(-1, 33, 3)
    dist = norm(np.diff(t, axis=1), axis=2).max(1)*32
    span = abs(np.diff(q, axis=0)).max(1)
    dt = np.maximum.reduce((2.1*span, np.sqrt(2.5*span), dist/.32, np.full_like(dist, .12)))
    return np.cumsum(np.ceil(dt/.008)*.008 + .14)


def perch(side):
    p = [.302*side - .008, .182, .655]
    q, ok = ik(p, tool([0, 1]))
    assert ok[0]
    return q[0]


# Conservative tiers for the boughs, decreasing radius with height. Approximate
# each gripper section by a rectangular cross section normal to the tool axis.
def clear(q, tree):
    path = q if len(q) == 1 else np.linspace(q[:-1], q[1:], 16).reshape(-1, 6)
    return clearances(path, tree).min()


def clearances(path, tree):
    arm = fk(path, 0)
    t = INV @ arm['tcp']
    p = t[:, :3, 3] - np.r_[tree, 0.]
    z = t[:, :3, 2]
    y = t[:, :3, 1]
    x = t[:, :3, 0]

    def gap(v, radius):
        h = v[:, 2]
        a = np.interp(h, [.0, .084, .114, .137, .166, .212, .314, .455, .54, .63, .66],
                       [.076, .076, .155, .211, .211, .205, .18, .132, .065, .022, 0])
        return np.hypot(*v[:, :2].T) - a - radius

    # Gripper, camera housing, wrist joints, and the length of the forearm.
    v = p - .135*z
    errs = [gap(p - .130*z, .035), gap(p - .198*z, .051), gap(p - .22*z - .095*y, .03)]
    for side in (-1, 1):
        errs.extend((gap(p - .082*z + side*.057*x, .016), gap(v + side*.055*x, .018),
                     gap(p - .222*z - .10*y + side*.045*x, .023)))
    elbow, w1, w2, w3 = [(INV @ arm[k + '_link'])[:, :3, 3] - np.r_[tree, 0.]
                         for k in ('forearm', 'wrist_1', 'wrist_2', 'wrist_3')]
    for a, b, n, r in ((elbow, w1, 10, .055), (w1, w2, 4, .052), (w2, w3, 4, .052)):
        errs.extend(gap(a + (b - a)*s, r) for s in np.linspace(0, 1, n))
    # Allow for the bundle exiting the forearm, then sagging towards the plate.
    fa, pl = INV @ arm['forearm_link'], INV @ arm['tool0']
    a = (fa @ [.071, -.087, .507, 1.])[:, :3] - np.r_[tree, 0.]
    b = (pl @ [.109, -.078, -.003, 1.])[:, :3] - np.r_[tree, 0.]
    # 5 mm cable radius plus 12 mm for model error (not a collision certificate).
    for t in (0., .3, .6, 1.):
        wire = (1 - t)*a + t*b - .28*t*(1 - t)*Z
        errs.append(gap(wire, .017))
    return np.min(errs, axis=0)


class Routes:
    """SDK collision checks for fixed hardware, in addition to the tree model."""

    def __init__(self):
        self.guard = Guard()
        self.look = {i: perch(i) for i in (-1, 1)}

    def obstructed(self, q):
        x = target(q, WIDTH)
        return self.guard.path(x, x)

    def fail(self, q):
        prev = target(q[0], WIDTH)
        for p in q[1:]:
            end = target(p, WIDTH)
            why = self.guard.path(prev, end)
            if why:
                return why
            prev = end

    def close(self):
        self.guard.close()


def bounds(a, d, side):
    x = np.array([-d[1], d[0]])
    w = np.clip((a - [side*.414, .016])/[.425, .49], [-.65, -.48], [.65, .42])
    r = np.clip(w @ x, -.34, .34)
    b = np.clip(w @ d, -.58, .27)
    return b, r


def poses(xy, d, b, r, f):
    # Normal to the paddle points forward; pitch and roll are independent.
    b, r, f = np.broadcast_arrays(b, r, f)
    y = np.column_stack((d, np.zeros(len(d)))) if d.ndim == 2 else np.r_[d, 0.]
    x = np.cross(Z, y)
    sb, cb, sr, cr = [a[..., None] for a in (np.sin(b), np.cos(b), np.sin(r), np.cos(r))]
    h = cb*y + sb*Z
    v = sb*y - cb*Z
    rot = np.stack(((cr*x - sr*v)*f[..., None], h*f[..., None], cr*v + sr*x), -1)
    low = .010 + (.016*cr + .032*abs(sr))*cb + .014*abs(sb)
    p = xy - (.010*sr + .0017*f[..., None])*x[..., :2]
    return np.concatenate((p, low), -1), rot


def slopes(point, d, side, end):
    # Sample normals around the neutral orientation and the direction toward
    # the centre of the reachable area. Angles in radians; both wrist flips.
    if end:
        x = np.array([-d[1], d[0]])
        roll = np.clip((point - [side*.455, .014]) @ x/.34, -.36, .36)
        nominal = [(p, r) for r in (0., roll) for p in (.64, .76, .55)]
        grid = [(p, r) for p in (.68, .84, .57, .91, .76) for r in (.19, -.19, .33, -.33, .46, -.46)]
    else:
        p, t = bounds(point, d, side)
        nominal = [(p, t), (-.21, 0.), (.12, 0.), (-.43, 0.), (p - .165, t), (.22, t), (-.52, t), (-.63, 0.)]
        grid = [(b, r) for b in (-.38, -.55, -.71, .12) for r in (.17, -.17, .33, -.33)]
    return np.array(nominal + grid)


def seek(g, gen, side, tree):
    """Prune both ends before validating the complete, interpolated push."""
    (a, b), (d0, d1) = gen(2)
    s = slopes(a, d0, side, False)
    e = slopes(b, d1, side, True)
    fs = np.array([1, -1])
    P0, R0 = poses(a, d0, *np.tile(s, (2, 1)).T, fs.repeat(len(s)))
    P1, R1 = poses(b, d1, *np.tile(e, (2, 1)).T, fs.repeat(len(e)))
    q, ok = ik(np.vstack((P0 + [0, 0, .135], P0, P1)), np.vstack((R0, R0, R1)))
    q0 = q[:len(P0)*2].reshape(2, -1, 6).transpose(1, 0, 2)
    q1 = q[len(P0)*2:]
    good0 = ok[:len(P0)*2].reshape(2, -1).all(0)
    good1 = ok[len(P0)*2:]
    end = np.flatnonzero(good1 & (clearances(q1, tree) > .006))
    ends = [j for j in end if not g.obstructed(q1[j])]
    if not ends:
        return
    order = np.argsort(np.tile(abs(s[:, 1])*.60 + abs(s[:, 0] - .09)*.15 + .006*np.arange(len(s)), 2))
    candidates = []
    for k in (0, 1):
        indices = [j for j in ends if j//len(e) == k]
        if not indices:
            continue
        starts = []
        for i in order:
            if i//len(s) != k or not good0[i]:
                continue
            if g.obstructed(q0[i, 1]) or g.obstructed(q0[i, 0]):
                continue
            path = np.vstack((g.look[side], q0[i]))
            if clear(path, tree) < .006 or g.fail(path[::-1]):
                continue
            starts.append(i%len(s))
            if len(starts) >= 3:
                break
        if not starts:
            continue
        for i in starts:
            for j in indices:
                j %= len(e)
                candidates.append((.07*k + j*.009 + abs(s[i, 1])*.55 + abs(e[j, 1])*.72
                                   + abs(s[i, 0] - .09)*.15 + .006*i, i, j, 1 - 2*k))
        if len(candidates) > 2:
            break
    candidates.sort()
    m = max(5, int(np.ceil(norm(b - a)/.039)) + 1, int(1 + np.ceil(np.arccos(np.clip(d0 @ d1, -1, 1))/.14)))
    for k in range(0, min(24, len(candidates)), 6):
        pack = candidates[k:k + 6]
        paths = []
        for _, i, j, f in pack:
            n = max(m, int(np.ceil(norm(e[j] - s[i])/.155)) + 1)
            xy, d = gen(n)
            v, w = poses(xy, d, *np.linspace(s[i], e[j], n).T, f)
            paths.append((np.vstack((v[0] + [0, 0, .135], v)), np.vstack((w[:1], w))))
        seg, ok = ik(np.vstack([v for v, w in paths]), np.vstack([w for v, w in paths]))
        for (v, w), (_, i, j, f) in zip(paths, pack):
            q, valid = seg[:len(v)], ok[:len(v)]
            seg, ok = seg[len(v):], ok[len(v):]
            if not valid.all() or abs(np.diff(q, axis=0)).max() > 1.:
                continue
            if clear(q, tree) < .006 or any(g.obstructed(t) for t in q[2:-1]):
                continue
            if g.fail(q[1:]):
                continue
            yield (*np.round([*s[i], *e[j]], 2).tolist(), f), np.vstack((g.look[side], q))


def wrap(g, way, side, tree):
    # Reverse out, raising the hand when possible.
    x = (INV @ fk(way, 0)['tcp'])[:, :3, 3]
    for j in range(len(way) - 2, 2, -1):
        if norm(x[j, :2] - tree) < .319:
            continue
        r = (INV @ fk(way[j], 0)['tcp'])[0, :3, :3]
        q, ok = ik(x[j] + [0., 0., .135], r)
        if not ok[0]:
            continue
        leave = np.vstack((way[j], q, g.look[side]))
        if clear(leave, tree) > .006 and not g.fail(leave):
            return np.vstack((way, way[-2:j - 1:-1], leave[1:]))
    return np.vstack((way, way[-2::-1]))


def guarded(g, way):
    """Split approaches whose full-speed stop plus transport delay would
    cross a workspace limit. Each piece ends at rest, along the same chord."""
    from sorbonne_control.control import PROFILE as m
    result=[way[0]]
    def piece(a,b,depth=0):
        d=b-a
        span=max(abs(d))
        if span<1.e-6:return True
        peak=min(m.joint_speed, np.sqrt(2*span/(1/m.joint_brake+1/m.joint_accel)))
        over=(m.reaction_s+m.dt)*peak/span
        if g.fail([a,b+d*over]):
            if depth>=6:return False
            c=b-.22*d
            return piece(a,c,depth+1) and piece(c,b,depth+1)
        result.append(b)
        return True
    if all(piece(a,b) for a,b in zip(way,way[1:])):
        return np.array(result)
